"""Traçabilité des expériences : version du code et des données, initialisation de MLflow."""
import hashlib
import subprocess
from pathlib import Path


def _sha(chemin):
    p = Path(chemin)
    if not p.exists():
        return "absent"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()[:16]


def _git(*args):
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return r.stdout.strip()
    except OSError:
        return ""


def commit_git():
    return _git("rev-parse", "HEAD") or "inconnu"


def code_modifie():
    return bool(_git("status", "--porcelain", "--", "src", "config", "tests"))


def version_donnees():
    return {"hash_dataset": _sha("data/processed/dataset_jour.csv"),
            "hash_manifest": _sha("data/metadata/manifest.json")}


def init_mlflow(cfg):
    import mlflow
    mlflow.set_tracking_uri(cfg["train"]["mlflow_uri"])
    mlflow.set_experiment("crues_isere")
    return mlflow
