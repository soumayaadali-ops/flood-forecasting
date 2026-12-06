import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from utils import charger_config, get_logger

log = get_logger("pipeline")
ETAT = Path("data/metadata/pipeline_state.json")
MANIFEST = Path("data/metadata/manifest.json")
SEUIL_CONTENU = 50 * 1024 * 1024   # au-delà, on hache la taille seulement
PY = sys.executable

ETAPES = [
    {"nom": "collecte_hydro", "cmd": [PY, "src/collecte_hydro.py"],
     "deps": ["src/collecte_hydro.py", "src/utils.py"],
     "params": ["station", "periode_elab", "hubeau"],
     "outs": ["data/raw/hubeau"]},
    {"nom": "collecte_geo", "cmd": [PY, "src/collecte_geo.py"],
     "deps": ["src/collecte_geo.py", "data/raw/hydrosheds"],
     "params": ["station", "geo"],
     "outs": ["data/interim/geo/bassin.geojson"]},
    {"nom": "collecte_meteo", "cmd": [PY, "src/collecte_meteo.py"],
     "deps": ["src/collecte_meteo.py", "data/interim/geo/bassin.geojson"],
     "params": ["meteo"],
     "outs": ["data/interim/meteo_bassin_jour.csv"]},
    {"nom": "collecte_satellite", "cmd": [PY, "src/collecte_satellite.py"],
     "deps": ["src/collecte_satellite.py", "data/interim/geo/bassin.geojson"],
     "params": ["satellite"],
     "outs": ["data/metadata/catalogue_sentinel_jours.csv"]},
    {"nom": "dataset", "cmd": [PY, "src/fusion.py"],
     "deps": ["src/fusion.py", "data/raw/hubeau", "data/interim/meteo_bassin_jour.csv",
              "data/metadata/catalogue_sentinel_jours.csv"],
     "params": ["dataset"],
     "outs": ["data/processed/dataset_jour.csv"]},
    {"nom": "validation", "cmd": [PY, "-m", "pytest", "tests", "-q"],
     "deps": ["tests", "src/fusion.py", "data/processed/dataset_jour.csv"],
     "params": ["dataset", "qualite", "train", "model"],
     "outs": []},
    {"nom": "train", "cmd": [PY, "src/train.py"],
     "deps": ["src/train.py", "src/entrainement.py", "src/metrics.py", "src/tracabilite.py", "src/models",
              "src/dataio", "data/processed/dataset_jour.csv"],
     "params": ["train", "model", "dataset"],
     "outs": ["models/runs.json"]},
    {"nom": "evaluate", "cmd": [PY, "src/evaluate.py"],
     "deps": ["src/evaluate.py", "src/metrics.py", "src/entrainement.py", "src/models", "models/runs.json",
              "data/processed/dataset_jour.csv"],
     "params": ["train", "model", "dataset"],
     "outs": ["reports/metrics.json"]},
]

DONNEES_CLES = ["data/processed/dataset_jour.csv", "data/interim/meteo_bassin_jour.csv",
                "data/metadata/catalogue_sentinel_jours.csv", "data/interim/geo/bassin.geojson"]
DOSSIERS_SAUVEGARDE = ["data/raw/hubeau", "data/raw/meteo", "data/interim", "data/processed", "data/metadata",
                       "models", "reports"]


def sha_fichier(p, complet=True):
    p = Path(p)
    if not complet and p.stat().st_size > SEUIL_CONTENU:
        return f"taille:{p.stat().st_size}"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def hash_chemin(chemin):
    p = Path(chemin)
    if not p.exists():
        return "absent"
    if p.is_file():
        return sha_fichier(p, complet=False)
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
        h.update(str(f.relative_to(p)).encode())
        h.update(sha_fichier(f, complet=False).encode())
    return h.hexdigest()


def hash_etape(e, cfg):
    h = hashlib.sha256()
    h.update(" ".join(e["cmd"][1:]).encode())
    for d in e["deps"]:
        h.update(d.encode())
        h.update(hash_chemin(d).encode())
    for k in e["params"]:
        h.update(json.dumps(cfg.get(k), sort_keys=True, default=str).encode())
    return h.hexdigest()


def charger_etat():
    return json.loads(ETAT.read_text(encoding="utf-8")) if ETAT.exists() else {}


def sauver_etat(etat):
    ETAT.parent.mkdir(parents=True, exist_ok=True)
    ETAT.write_text(json.dumps(etat, indent=2), encoding="utf-8")


def sorties_presentes(e):
    return all(Path(o).exists() for o in e["outs"])


def ecrire_manifest():
    fichiers = list(DONNEES_CLES) + sorted(str(f) for f in Path("data/raw/hubeau").glob("*.csv"))
    contenu = {}
    for f in fichiers:
        p = Path(f)
        if p.exists():
            contenu[f] = {"sha256": sha_fichier(p), "octets": p.stat().st_size,
                          "modifie": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")}
    MANIFEST.write_text(json.dumps({"genere": datetime.now().isoformat(timespec="seconds"),
                                    "fichiers": contenu}, indent=2), encoding="utf-8")
    log.info("Manifeste ecrit : %d fichiers -> %s", len(contenu), MANIFEST)


def dossier_sauvegarde(cfg):
    return Path(cfg.get("pipeline", {}).get("sauvegarde", "../sauvegarde-donnees"))


def sauvegarder(cfg):
    dest = dossier_sauvegarde(cfg)
    for d in DOSSIERS_SAUVEGARDE:
        if Path(d).exists():
            shutil.copytree(d, dest / d, dirs_exist_ok=True)
    log.info("Donnees sauvegardees dans %s", dest.resolve())


def restaurer(cfg):
    dest = dossier_sauvegarde(cfg)
    if not dest.exists():
        sys.exit("Dossier de sauvegarde introuvable : " + str(dest))
    for d in DOSSIERS_SAUVEGARDE:
        if (dest / d).exists():
            shutil.copytree(dest / d, d, dirs_exist_ok=True)
    log.info("Donnees restaurees depuis %s", dest.resolve())


def main():
    ap = argparse.ArgumentParser(description="Pipeline de donnees (crues Isere)")
    ap.add_argument("--force", nargs="*", default=[], help="etapes a relancer quoi qu'il arrive")
    ap.add_argument("--adopt", action="store_true", help="enregistrer l'etat actuel sans rien executer")
    ap.add_argument("--sauvegarde", action="store_true")
    ap.add_argument("--restaurer", action="store_true")
    a = ap.parse_args()
    cfg = charger_config()

    if a.sauvegarde:
        return sauvegarder(cfg)
    if a.restaurer:
        return restaurer(cfg)

    etat = charger_etat()
    if a.adopt:
        for e in ETAPES:
            if sorties_presentes(e):
                etat[e["nom"]] = hash_etape(e, cfg)
        sauver_etat(etat)
        ecrire_manifest()
        log.info("Etat actuel enregistre : aucune etape executee")
        return

    for e in ETAPES:
        nom = e["nom"]
        h = hash_etape(e, cfg)
        if etat.get(nom) == h and sorties_presentes(e) and nom not in a.force:
            log.info("[%s] a jour : ignoree", nom)
            continue
        log.info("[%s] execution...", nom)
        r = subprocess.run(e["cmd"], check=False)
        if r.returncode != 0:
            log.error("[%s] ECHEC (code %d) : pipeline arrete", nom, r.returncode)
            sys.exit(1)
        etat[nom] = h
        sauver_etat(etat)
        log.info("[%s] termine", nom)
    ecrire_manifest()
    log.info("Pipeline termine avec succes")


if __name__ == "__main__":
    main()
