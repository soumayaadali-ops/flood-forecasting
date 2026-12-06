"""Visualisations de la Tache 4 : courbes d'apprentissage et crue de 2023.

Usages :
    python src/plots.py --verifier   # controle de l'alignement des dates (sans MLflow)
    python src/plots.py --courbes    # courbes d'apprentissage (necessite mlflow.db)
    python src/plots.py --crue       # crue 2023 (necessite models/ et runs.json)
    python src/plots.py              # courbes + crue
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from dataio.dataset import collate_multimodal, construire_datasets  # noqa: E402
from entrainement import predire  # noqa: E402
from models.multimodal import construire_modele  # noqa: E402
from utils import charger_config  # noqa: E402

SORTIE = Path("reports/plots")
HORIZON = 3  # horizon trace pour la crue (jours)
DEBUT_CRUE, FIN_CRUE = "2023-11-01", "2023-12-31"
CLES_NOM = ["modele", "nom", "experience", "exp", "name"]  # FIX: cle du nom dans runs.json
CLES_SEED = ["seed", "graine"]  # FIX: cle de la graine dans runs.json


# ----------------------------------------------------------------- utilitaires
def charger_test(cfg):
    _, _, test = construire_datasets(cfg)
    loader = DataLoader(test, batch_size=cfg["train"]["batch"], shuffle=False,
                        collate_fn=collate_multimodal)
    return test, loader


def chemin_dataset():
    for c in ("data/processed/dataset_jour.csv", "data/sample/dataset_sample.csv"):
        if Path(c).exists():
            return c
    raise FileNotFoundError("dataset_jour.csv introuvable dans data/processed")


def aligner_dates(q_t):
    """Retrouve les lignes du CSV (split test) qui correspondent aux echantillons."""
    df = pd.read_csv(chemin_dataset(), parse_dates=["date"])
    df = df[df["split"] == "test"].sort_values("date").reset_index(drop=True)
    q = df["q_m3s"].to_numpy()
    n = len(q_t)
    for o in range(0, 90):
        if o + n <= len(q) and np.allclose(q[o:o + n], q_t, rtol=1e-3, atol=1e-3):
            return df.iloc[o:o + n].reset_index(drop=True), o
    raise RuntimeError("Alignement impossible : q_t ne correspond a aucune plage du CSV test. "
                       "Envoyer ce message a Souma.")


def champ(r, cles):
    for k in cles:
        if k in r:
            return r[k]
    raise KeyError(f"Aucune des cles {cles} dans {list(r)}")  # FIX: adapter CLES_NOM / CLES_SEED


def lire_runs():
    runs = json.loads(Path("models/runs.json").read_text(encoding="utf-8"))
    return list(runs.values()) if isinstance(runs, dict) else runs


# ----------------------------------------------------------------- verification
def verifier(cfg):
    test, loader = charger_test(cfg)
    q_t = np.concatenate([b["q_t"].numpy() for b in loader])
    y_raw = np.concatenate([b["y_raw"].numpy() for b in loader])
    lignes, o = aligner_dates(q_t)
    hz = cfg["dataset"]["horizons"]
    k = hz.index(HORIZON)
    ok = np.allclose(lignes[f"y_p{HORIZON}"].to_numpy(), y_raw[:, k], rtol=1e-3, atol=1e-3)
    print(f"echantillons test : {len(q_t)}, decalage CSV : {o}")
    print(f"dates : {lignes['date'].min().date()} -> {lignes['date'].max().date()}")
    print(f"y_raw[:, {k}] == y_p{HORIZON} du CSV : {ok}")
    print(f"jours de crue 2023 : {((lignes['date'] >= DEBUT_CRUE) & (lignes['date'] <= FIN_CRUE)).sum()}")


# ----------------------------------------------------------------- crue 2023
def crue_2023(cfg):
    test, loader = charger_test(cfg)
    hz = cfg["dataset"]["horizons"]
    k = hz.index(HORIZON)
    runs = lire_runs()
    try:
        metrics = json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))["modeles"]
    except OSError:
        metrics = {}

    courbes, q_t, y_raw = {}, None, None
    for nom in ["unimodal_meteo", "fusion_simple", "fusion_retenue"]:
        cible = [r for r in runs if champ(r, CLES_NOM) == nom and int(champ(r, CLES_SEED)) == 0]
        if not cible:
            print("run absent pour", nom, "(graine 0)")
            continue
        ckpt = cible[-1]["checkpoint"]
        model = construire_modele(cfg["model"]["experiences"][nom], cfg["model"], len(hz))
        model.load_state_dict(torch.load(ckpt, weights_only=True))
        p = predire(model, loader)
        q_t, y_raw = p["q_t"], p["y_raw"]
        pred = q_t * np.exp(p["y_hat"][:, k])  # FIX: confirmer avec Souma que y_hat est un log-rapport
        courbes[nom] = pred
        rmse = float(np.sqrt(np.mean((pred - y_raw[:, k]) ** 2)))
        ref = metrics.get(nom, {}).get(f"rmse_p{HORIZON}", {}).get("moy")
        print(f"{nom} : RMSE +{HORIZON} j calcule = {rmse:.2f} (metrics.json, moyenne 3 graines : {ref})")
    if q_t is None:
        raise SystemExit("Aucun modele charge : verifier models/runs.json")

    lignes, _ = aligner_dates(q_t)
    dates = lignes["date"] + pd.Timedelta(days=HORIZON)  # date de la cible
    masque = ((dates >= DEBUT_CRUE) & (dates <= FIN_CRUE)).to_numpy()

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates[masque], y_raw[masque, k], color="black", lw=2.2, label="Observe")
    ax.plot(dates[masque], q_t[masque], color="grey", ls="--", lw=1.4, label="Persistance")
    etiquettes = {"unimodal_meteo": "GRU meteo seule", "fusion_simple": "Fusion simple",
                  "fusion_retenue": "Fusion retenue (FiLM + porte)"}
    for nom, pred in courbes.items():
        ax.plot(dates[masque], pred[masque], lw=1.5, label=etiquettes[nom])
    ax.set_title(f"Crue de nov.-dec. 2023 : debit a +{HORIZON} jours (graine 0)")
    ax.set_xlabel("Date de la cible")
    ax.set_ylabel("Debit (m3/s)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    SORTIE.mkdir(parents=True, exist_ok=True)
    fichier = SORTIE / "crue_2023.png"
    fig.savefig(fichier, dpi=150)
    plt.close(fig)
    print("ecrit :", fichier)


# ----------------------------------------------------------------- courbes MLflow
def cle_metrique(cles, motifs, exclure=()):
    for k in cles:
        if all(m in k for m in motifs) and not any(e in k for e in exclure):
            return k
    return None


def courbes_apprentissage(cfg):
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(cfg["train"]["mlflow_uri"])
    client = MlflowClient()
    exps = [e.experiment_id for e in client.search_experiments()]
    derniers = {}  # (modele, graine) -> run le plus recent
    for r in client.search_runs(exps):
        nom_run = r.data.tags.get("mlflow.runName", "")
        if "_s" not in nom_run:
            continue
        nom, graine = nom_run.rsplit("_s", 1)
        cle = (nom, graine)
        if cle not in derniers or r.info.start_time > derniers[cle].info.start_time:
            derniers[cle] = r
    if not derniers:
        raise SystemExit("Aucun run MLflow : lancer d'abord src/train.py")

    par_modele = {}
    for (nom, graine), r in derniers.items():
        par_modele.setdefault(nom, []).append((graine, r))

    SORTIE.mkdir(parents=True, exist_ok=True)
    for nom, liste in sorted(par_modele.items()):
        cles = list(liste[0][1].data.metrics)
        k_train = cle_metrique(cles, ["train"], exclure=("rmse",)) or cle_metrique(cles, ["perte"])  # FIX
        k_val = "val_rmse_moy" if "val_rmse_moy" in cles else cle_metrique(
            cles, ["val", "rmse"], exclure=("meilleur",))  # FIX: nom de la metrique de validation
        if not k_train or not k_val:
            print(f"{nom} : metriques non reconnues, disponibles : {cles}")
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for graine, r in sorted(liste):
            for ax, k in zip(axes, (k_train, k_val)):
                h = sorted(client.get_metric_history(r.info.run_id, k), key=lambda m: m.step)
                ax.plot([m.step for m in h], [m.value for m in h], label=f"graine {graine}")
        axes[0].set_title(f"{nom} : {k_train}")
        axes[1].set_title(f"{nom} : {k_val}")
        for ax in axes:
            ax.set_xlabel("Epoque")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fichier = SORTIE / f"courbes_{nom}.png"
        fig.savefig(fichier, dpi=150)
        plt.close(fig)
        print("ecrit :", fichier)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifier", action="store_true")
    ap.add_argument("--courbes", action="store_true")
    ap.add_argument("--crue", action="store_true")
    a = ap.parse_args()
    config = charger_config()
    if a.verifier:
        verifier(config)
    else:
        tout = not (a.courbes or a.crue)
        if a.courbes or tout:
            courbes_apprentissage(config)
        if a.crue or tout:
            crue_2023(config)