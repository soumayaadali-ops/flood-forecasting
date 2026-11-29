import sys

import pandas as pd
import requests

from utils import charger_config, creer_dossier


def lister_stations(departement):
    cfg = charger_config()
    url = cfg["hubeau"]["base_url"] + "/referentiel/stations"
    params = {"code_departement": departement,
              "en_service": 1,
              "size": 200,
              "format": "json"}
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    df = pd.json_normalize(r.json()["data"])
    colonnes = ["code_station", "libelle_station", "libelle_cours_eau",
                "longitude_station", "latitude_station"]
    colonnes = [c for c in colonnes if c in df.columns]
    return df[colonnes]


if __name__ == "__main__":
    dep = sys.argv[1] if len(sys.argv) > 1 else "38"
    stations = lister_stations(dep)
    creer_dossier("data/metadata")
    stations.to_csv("data/metadata/stations.csv", index=False)
    print(stations.to_string())
    print(f"\n{len(stations)} stations enregistrées dans data/metadata/stations.csv")