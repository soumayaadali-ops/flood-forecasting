"""Évaluation sur l'ensemble de test (une seule fois par modèle final) + tableau comparatif."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from dataio.dataset import construire_datasets
from entrainement import charger, predire
from metrics import calculer
from models.multimodal import construire_modele
from tracabilite import init_mlflow
from utils import charger_config, creer_dossier, get_logger

log = get_logger("evaluate")
MODALITES = {"persistance": "débit (passé)", "unimodal_debit": "débit", "unimodal_meteo": "météo",
             "fusion_simple": "débit + météo", "fusion_retenue": "débit + météo"}
LIBELLES = {"persistance": "Persistance", "unimodal_debit": "GRU débit seul", "unimodal_meteo": "GRU météo seule",
            "fusion_simple": "Fusion simple (concaténation)", "fusion_retenue": "Fusion retenue (FiLM + porte)"}


def propre(x):
    if isinstance(x, dict):
        return {k: propre(v) for k, v in x.items()}
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def agreger(liste, cle):
    v = np.array([r[cle] for r in liste if cle in r and r[cle] is not None and math.isfinite(r[cle])], dtype=float)
    if len(v) == 0:
        return None
    return {"moy": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


def fmt(a, nd=2):
    return "n/d" if a is None else (f"{a['moy']:.{nd}f} ± {a['std']:.{nd}f}" if a["n"] > 1 else f"{a['moy']:.{nd}f}")


def main():
    cfg = charger_config()
    t, hz = cfg["train"], cfg["dataset"]["horizons"]
    train, _, test = construire_datasets(cfg)
    seuil = float(np.quantile(train.q_t, t["quantile_crue"]))
    loader = charger(test, t["batch"], False)
    runs = json.loads(Path("models/runs.json").read_text(encoding="utf-8"))
    mlflow = init_mlflow(cfg)

    par_exp, infos = {}, {}
    for r in runs:
        exp_cfg = cfg["model"]["experiences"][r["exp"]]
        model = construire_modele(exp_cfg, cfg["model"], len(hz))
        model.load_state_dict(torch.load(r["checkpoint"], weights_only=True))
        p = predire(model, loader)
        res = calculer(p["y_raw"], p["q_t"], p["y_hat"], seuil, hz)
        res["gate_moyen"] = p["gate_moyen"]
        if exp_cfg["type"].startswith("fusion"):
            for masque, nom in ((("meteo",), "sans_meteo"), (("debit",), "sans_debit")):
                pm = predire(model, loader, masque)
                rm = calculer(pm["y_raw"], pm["q_t"], pm["y_hat"], seuil, hz)
                res[f"rmse_moy_{nom}"], res[f"rmse_crue_moy_{nom}"] = rm["rmse_moy"], rm["rmse_crue_moy"]
        with mlflow.start_run(run_id=r["run_id"]):
            mlflow.log_metrics({f"test_{k}": v for k, v in res.items() if isinstance(v, float) and math.isfinite(v)})
        par_exp.setdefault(r["exp"], []).append(res)
        infos.setdefault(r["exp"], []).append(r)

    # Persistance : le débit de demain est celui d'aujourd'hui (variation nulle)
    debut = test.L - 1
    y_raw, q_t = test.y_raw[debut:], test.q_t[debut:]
    pers = calculer(y_raw, q_t, np.zeros_like(y_raw), seuil, hz)
    with mlflow.start_run(run_name="persistance"):
        mlflow.set_tag("type_modele", "persistance")
        mlflow.log_metrics({f"test_{k}": v for k, v in pers.items() if isinstance(v, float) and math.isfinite(v)})
    par_exp = {"persistance": [pers], **par_exp}

    cles = ["rmse_moy", "rmse_crue_moy", "mae_moy", "nse_p1", "nse_p2", "nse_p3", "rmse_p1", "rmse_p2", "rmse_p3",
            "gate_moyen", "rmse_moy_sans_meteo", "rmse_moy_sans_debit", "rmse_crue_moy_sans_meteo",
            "rmse_crue_moy_sans_debit"]
    sortie = {"seuil_crue_m3s": seuil, "n_test": int(len(test)),
              "n_crue_test": [int(pers[f"n_crue_p{h}"]) for h in hz], "modeles": {}}
    for exp, liste in par_exp.items():
        entree = {c: agreger(liste, c) for c in cles}
        entree["n_graines"] = len(liste)
        if exp in infos:
            entree["n_params"] = infos[exp][0]["n_params"]
            entree["temps_epoque_s"] = float(np.mean([i["temps_epoque_s"] for i in infos[exp]]))
        sortie["modeles"][exp] = entree

    creer_dossier("reports")
    Path("reports/metrics.json").write_text(json.dumps(propre(sortie), indent=2, ensure_ascii=False), encoding="utf-8")

    lignes = ["| Modèle | Modalités | RMSE moyen (m³/s) | RMSE sur les crues (m³/s) | NSE à +3 j | Paramètres | Temps/époque (s) |",
              "|---|---|---|---|---|---|---|"]
    for exp, e in sortie["modeles"].items():
        lignes.append(f"| {LIBELLES[exp]} | {MODALITES[exp]} | {fmt(e['rmse_moy'])} | {fmt(e['rmse_crue_moy'])} | "
                      f"{fmt(e['nse_p3'], 3)} | {e.get('n_params', 0)} | {e.get('temps_epoque_s', 0):.1f} |")
    lignes += ["", f"Seuil de crue (95e centile du train) : {seuil:.1f} m³/s ; échantillons de test : {len(test)} ; "
               f"échantillons de crue par horizon : {sortie['n_crue_test']}."]
    Path("reports/results_table.md").write_text("\n".join(lignes), encoding="utf-8")
    print("\n".join(lignes))
    log.info("Résultats -> reports/metrics.json et reports/results_table.md")


if __name__ == "__main__":
    main()
