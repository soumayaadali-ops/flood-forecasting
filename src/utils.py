import logging
from pathlib import Path

import yaml


def charger_config(chemin="config/config.yaml"):
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_logger(nom):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s")
    return logging.getLogger(nom)


def creer_dossier(chemin):
    Path(chemin).mkdir(parents=True, exist_ok=True)