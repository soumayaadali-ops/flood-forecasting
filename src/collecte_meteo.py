import glob
import json
import time
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point

from collecte_hydro import ecrire_journal
from utils import charger_config, creer_dossier, get_logger

log = get_logger("collecte_meteo")
URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["precipitation_sum", "snowfall_sum", "temperature_2m_mean"]


def grille(bassin, pas):
    """Points régulièrement espacés situés à l'intérieur du bassin."""
    minx, miny, maxx, maxy = bassin.total_bounds
    geom = bassin.geometry.iloc[0]
    pts = []
    for lon in np.arange(minx, maxx + pas, pas):
        for lat in np.arange(miny, maxy + pas, pas):
            if geom.contains(Point(lon, lat)):
                pts.append((round(float(lat), 4), round(float(lon), 4)))
    if len(pts) < 3:
        c = geom.representative_point()
        pts.append((round(c.y, 4), round(c.x, 4)))
    return pts


def requete(lats, lons, debut, fin):
    params = {"latitude": ",".join(map(str, lats)), "longitude": ",".join(map(str, lons)),
              "start_date": debut, "end_date": fin,
              "daily": ",".join(VARS), "timezone": "GMT"}
    for essai in range(6):
        r = requests.get(URL, params=params, timeout=120)
        if r.status_code == 429:
            attente = 60 * (essai + 1)
            log.warning("429 (quota) : pause de %d s", attente)
            time.sleep(attente)
            continue
        r.raise_for_status()
        js = r.json()
        return js if isinstance(js, list) else [js]
    raise RuntimeError("Open-Meteo : quota dépassé, réessayer plus tard")


def collecter(points, debut, fin, taille_lot=10):
    lignes = []
    for annee in range(int(debut[:4]), int(fin[:4]) + 1):
        d = max(debut, f"{annee}-01-01")
        f = min(fin, f"{annee}-12-31")
        for i in range(0, len(points), taille_lot):
            lot = points[i:i + taille_lot]
            res = requete([p[0] for p in lot], [p[1] for p in lot], d, f)
            for k, r in enumerate(res):
                df = pd.DataFrame(r["daily"])
                df["point"] = i + k
                df["lat_grille"] = r["latitude"]
                df["lon_grille"] = r["longitude"]
                df["altitude_m"] = r.get("elevation")
                lignes.append(df)
            time.sleep(1)
        log.info("Année %d : %d points", annee, len(points))
    return pd.concat(lignes, ignore_index=True)


def verifier(moy, cfg):
    """Contrôles de cohérence : pluie annuelle, lien avec le débit, pluie avant les crues."""
    p = moy.set_index("time")["precipitation_sum"]
    complet = p[(p.index >= "2011-01-01") & (p.index <= "2025-12-31")]
    annuel = complet.groupby(complet.index.year).sum()
    print("\n=== Pluie annuelle moyenne sur le bassin (mm) ===")
    print(annuel.round(0).to_string())
    print("Moyenne : %.0f mm/an" % annuel.mean())

    q = pd.read_csv(sorted(glob.glob("data/raw/hubeau/*QmnJ*.csv"))[-1])
    q["date"] = pd.to_datetime(q["date_obs_elab"])
    q = (q.set_index("date")["resultat_obs_elab"] / 1000).sort_index()

    dq = q.shift(-1) - q                     # variation de débit le lendemain
    p2 = p.rolling(2).sum()                  # pluie des jours t-1 et t (passée)
    commun = dq.dropna().index.intersection(p2.dropna().index)
    print("\nCorrélation pluie(t-1..t) / variation du débit à t+1 : %.2f"
          % np.corrcoef(p2[commun], dq[commun])[0, 1])

    print("\n=== Pluie cumulée sur les 3 jours avant chaque pic ===")
    top = q[q > 650]
    ep = (top.index.to_series().diff().dt.days.fillna(99) > 5).cumsum()
    for _, g in top.groupby(ep):
        pic = g.idxmax()
        w = p[(p.index >= pic - pd.Timedelta(days=3)) & (p.index < pic)]
        s = moy.set_index("time")["snowfall_sum"][w.index].sum()
        print(f"{pic.date()} Q={g.max():.0f} m3/s | pluie 3 j : {w.sum():.0f} mm | neige : {s:.0f} cm")


if __name__ == "__main__":
    cfg = charger_config()
    m = cfg.get("meteo", {})
    debut = m.get("debut", "2010-01-01")
    fin = m.get("fin", "2026-10-31")
    pas = float(m.get("pas_grille_deg", 0.15))

    bassin = gpd.read_file(Path(cfg.get("geo", {}).get("sortie", "data/interim/geo")) / "bassin.geojson").to_crs(4326)
    points = grille(bassin, pas)
    log.info("Grille : %d points (pas %.2f deg)", len(points), pas)

    brut = collecter(points, debut, fin)
    creer_dossier("data/raw/meteo")
    creer_dossier("data/interim")
    horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
    f_brut = f"data/raw/meteo/open_meteo_points_{horodatage}.csv"
    brut.to_csv(f_brut, index=False)                      # brut, non modifié

    moy = (brut.groupby("time")[VARS].mean().reset_index())
    moy["time"] = pd.to_datetime(moy["time"])
    moy["nb_points"] = brut.groupby("time")["point"].nunique().values
    moy.to_csv("data/interim/meteo_bassin_jour.csv", index=False)

    manquants = int(brut["precipitation_sum"].isna().sum())
    ecrire_journal(cfg["chemins"]["logs"], {
        "date_collecte": datetime.now().isoformat(timespec="seconds"),
        "station": cfg["station"]["code"], "type": "meteo", "grandeur": "precip_neige_temp",
        "nb_lignes": len(brut), "nb_manquants": manquants,
        "date_premiere_mesure": str(moy["time"].min().date()),
        "date_derniere_mesure": str(moy["time"].max().date()), "fichier": f_brut})

    stats = {"points": len(points), "jours": int(len(moy)), "manquants_precip": manquants,
             "altitude_min_max_m": [float(brut["altitude_m"].min()), float(brut["altitude_m"].max())]}
    Path("data/metadata/stats_meteo.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    verifier(moy, cfg)