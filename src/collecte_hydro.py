import time
from datetime import datetime

import pandas as pd
import requests

from utils import charger_config, creer_dossier, get_logger

log = get_logger("collecte_hydro")


def telecharger(url, params):
    """Télécharge toutes les pages d'un endpoint Hub'Eau."""
    lignes = []
    while url:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()          # 200 et 206 sont acceptés
        js = r.json()
        lignes += js.get("data", [])
        url = js.get("next")          # lien vers la page suivante
        params = None                 # déjà inclus dans "next"
        time.sleep(0.3)               # politesse envers l'API
    return pd.DataFrame(lignes)


def collecter_temps_reel(cfg, grandeur):
    """Mesures à 5 min (fenêtre récente, environ 1 mois)."""
    url = cfg["hubeau"]["base_url"] + "/observations_tr"
    params = {"code_entite": cfg["station"]["code"],
              "grandeur_hydro": grandeur,
              "size": cfg["hubeau"]["taille_page"],
              "sort": "asc"}
    return telecharger(url, params)


def collecter_journalier(cfg, grandeur_elab="QmnJ"):
    """Débit moyen journalier, historique long."""
    url = cfg["hubeau"]["base_url"] + "/obs_elab"
    params = {"code_entite": cfg["station"]["code"],
              "grandeur_hydro_elab": grandeur_elab,
              "date_debut_obs_elab": cfg["periode_elab"]["debut"],
              "date_fin_obs_elab": cfg["periode_elab"]["fin"],
              "size": cfg["hubeau"]["taille_page"],
              "sort": "asc"}
    return telecharger(url, params)


def ecrire_journal(chemin, ligne):
    """Ajoute une ligne au journal de collecte (DataOps)."""
    df = pd.DataFrame([ligne])
    existe = pd.io.common.file_exists(chemin)
    df.to_csv(chemin, mode="a", header=not existe, index=False)


def sauvegarder(df, nom, cfg, colonne_valeur, colonne_date, type_collecte):
    code = cfg["station"]["code"]
    dossier = cfg["chemins"]["raw_hubeau"]
    creer_dossier(dossier)
    horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
    fichier = f"{dossier}/{code}_{nom}_{horodatage}.csv"

    if df.empty:
        log.warning("%s : aucune donnée reçue", nom)
        n, manquants, debut, fin = 0, 0, "", ""
    else:
        df.to_csv(fichier, index=False)          # brut, non modifié
        n = len(df)
        manquants = int(df[colonne_valeur].isna().sum())
        debut, fin = df[colonne_date].min(), df[colonne_date].max()
        log.info("%s : %d lignes -> %s", nom, n, fichier)

    ecrire_journal(cfg["chemins"]["logs"], {
        "date_collecte": datetime.now().isoformat(timespec="seconds"),
        "station": code,
        "type": type_collecte,
        "grandeur": nom,
        "nb_lignes": n,
        "nb_manquants": manquants,
        "date_premiere_mesure": debut,
        "date_derniere_mesure": fin,
        "fichier": fichier if n else "",
    })


if __name__ == "__main__":
    cfg = charger_config()
    creer_dossier("data/metadata")

    # 1) Temps réel : H et Q à 5 minutes
    for g in cfg["station"]["grandeur"]:
        df = collecter_temps_reel(cfg, g)
        sauvegarder(df, g, cfg, "resultat_obs", "date_obs", "temps_reel")

    # 2) Historique long : débit moyen journalier
    try:
        df = collecter_journalier(cfg, "QmnJ")
        sauvegarder(df, "QmnJ", cfg, "resultat_obs_elab",
                    "date_obs_elab", "journalier")
    except requests.HTTPError as e:
        log.error("Historique journalier indisponible : %s", e)