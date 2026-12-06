"""Entraînement des baselines et du modèle de fusion, suivi MLflow.

python src/train.py          # entraînement complet (3 graines par modèle) + MLflow
python src/train.py --fumee  # entraînement de fumée : 1 époque, échantillon, sans MLflow (CI)
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from dataio.dataset import construire_datasets
from entrainement import charger, creer_optimiseur, entrainer_epoque, evaluer, fixer_graine
from models.multimodal import compter_parametres, construire_modele
from tracabilite import code_modifie, commit_git, init_mlflow, version_donnees
from utils import charger_config, creer_dossier, get_logger

log = get_logger("train")


def entrainer(nom, exp_cfg, cfg, seed, datasets, seuil, epochs, callback=None):
    t, hz = cfg["train"], cfg["dataset"]["horizons"]
    train, val, _ = datasets
    fixer_graine(seed)
    model = construire_modele(exp_cfg, cfg["model"], len(hz))
    opt = creer_optimiseur(model, t)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    tl, vl = charger(train, t["batch"], True, seed), charger(val, t["batch"], False)
    meilleur, etat, sans_progres, meilleure_ep, durees, hist = float("inf"), None, 0, 0, [], []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        perte = entrainer_epoque(model, tl, opt, seuil, t, exp_cfg)
        duree = time.perf_counter() - t0
        v = evaluer(model, vl, seuil, hz)
        sched.step(v["rmse_moy"])
        durees.append(duree)
        m = {"train_perte": perte, "val_rmse_moy": v["rmse_moy"], "val_nse_p3": v["nse_p3"],
             "temps_epoque_s": duree, "lr": opt.param_groups[0]["lr"]}
        hist.append(m)
        if callback:
            callback(ep, m)
        log.info("%s s%d ep%02d | perte %.5f | val RMSE %.2f m3/s | %.1f s", nom, seed, ep, perte, v["rmse_moy"], duree)
        if v["rmse_moy"] < meilleur - 1e-6:
            meilleur, etat, sans_progres, meilleure_ep = v["rmse_moy"], copy.deepcopy(model.state_dict()), 0, ep
        else:
            sans_progres += 1
            if sans_progres >= t["patience"]:
                log.info("%s s%d : arrêt anticipé à l'époque %d", nom, seed, ep)
                break
    return {"state": etat, "val_rmse_moy": meilleur, "meilleure_epoque": meilleure_ep,
            "temps_epoque": float(np.mean(durees)), "n_params": compter_parametres(model), "hist": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fumee", action="store_true")
    a = ap.parse_args()
    cfg = charger_config()
    t = cfg["train"]
    chemin = "data/sample/dataset_sample.csv" if a.fumee else None
    datasets = construire_datasets(cfg, chemin)
    seuil = float(np.quantile(datasets[0].q_t, t["quantile_crue"]))
    exps = {k: v for k, v in cfg["model"]["experiences"].items() if v.get("type")}
    log.info("Seuil de crue (quantile %.2f du train) : %.1f m3/s", t["quantile_crue"], seuil)

    if a.fumee:
        for nom, ec in exps.items():
            r = entrainer(nom, ec, cfg, 0, datasets, seuil, 1)
            assert np.isfinite(r["val_rmse_moy"]), f"{nom} : métrique non finie"
        log.info("Entraînement de fumée réussi")
        return

    mlflow = init_mlflow(cfg)
    creer_dossier("models")
    tags_base = {"commit_git": commit_git(), "code_modifie": str(code_modifie()),
                 **version_donnees(), "auteur": t.get("auteur", "binome")}
    runs = []
    for nom, ec in exps.items():
        for seed in t["seeds"]:
            with mlflow.start_run(run_name=f"{nom}_s{seed}") as run:
                mlflow.set_tags({**tags_base, "type_modele": nom.replace("_", "-")})
                mlflow.log_params({**{f"train.{k}": v for k, v in t.items() if k != "seeds"},
                                   **{f"exp.{k}": v for k, v in ec.items()},
                                   "model.d": cfg["model"]["d"], "model.dropout": cfg["model"]["dropout"],
                                   "dataset.tau_max": cfg["dataset"]["tau_max"], "seed": seed,
                                   "seuil_crue_m3s": round(seuil, 2)})
                res = entrainer(nom, ec, cfg, seed, datasets, seuil, t["epochs"],
                                callback=lambda ep, m: mlflow.log_metrics(m, step=ep))
                ckpt = f"models/{nom}_s{seed}.pt"
                torch.save(res["state"], ckpt)
                mlflow.log_artifact(ckpt)
                mlflow.log_artifact("config/config.yaml")
                mlflow.log_metrics({"val_meilleur_rmse_moy": res["val_rmse_moy"], "n_params": res["n_params"],
                                    "meilleure_epoque": res["meilleure_epoque"]})
                runs.append({"exp": nom, "seed": seed, "run_id": run.info.run_id, "checkpoint": ckpt,
                             "n_params": res["n_params"], "temps_epoque_s": res["temps_epoque"],
                             "val_rmse_moy": res["val_rmse_moy"], "meilleure_epoque": res["meilleure_epoque"]})
    Path("models/runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    log.info("%d entraînements terminés -> models/runs.json", len(runs))


if __name__ == "__main__":
    main()
