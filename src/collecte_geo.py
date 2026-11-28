import json
import re
from pathlib import Path

import geopandas as gpd
import matplotlib
import pandas as pd
from shapely.geometry import Point

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import charger_config, creer_dossier, get_logger

log = get_logger("collecte_geo")
CRS_M = 2154  # Lambert-93 : surfaces et distances en mètres


def coord_station(cfg):
    st = cfg["station"]
    if "longitude" in st and "latitude" in st:
        return float(st["longitude"]), float(st["latitude"])
    df = pd.read_csv("data/metadata/stations.csv")
    ligne = df[df["code_station"] == st["code"]].iloc[0]
    return float(ligne["longitude_station"]), float(ligne["latitude_station"])


def trouver_hybas(racine, niveau):
    """Cherche hybas_eu_levXX_v1c.shp ; prend le niveau demandé ou le plus proche."""
    fichiers = {}
    for f in Path(racine).rglob("hybas_eu_lev*_v1c.shp"):
        fichiers[int(re.search(r"lev(\d+)", f.name).group(1))] = f
    if not fichiers:
        raise FileNotFoundError("Aucun hybas_eu_lev*_v1c.shp dans " + str(racine))
    log.info("Niveaux HydroBASINS trouvés : %s", sorted(fichiers))
    n = niveau if niveau in fichiers else min(fichiers, key=lambda k: abs(k - niveau))
    if n != niveau:
        log.warning("Niveau %d absent, utilisation du niveau %d", niveau, n)
    return n, fichiers[n]


def trouver_rivers(racine):
    liste = list(Path(racine).rglob("HydroRIVERS_v10_eu.shp"))
    if not liste:
        raise FileNotFoundError("HydroRIVERS_v10_eu.shp introuvable dans " + str(racine))
    return liste[0]


def bassin_amont(gdf, pt):
    """Polygone contenant la station + tous les polygones situés en amont."""
    cand = gdf[gdf.contains(pt)]
    if cand.empty:  # station au bord d'un polygone
        cand = gdf.loc[[gdf.geometry.distance(pt).idxmin()]]
    depart = cand.iloc[0]
    enfants = gdf.groupby("NEXT_DOWN")["HYBAS_ID"].apply(list).to_dict()
    vus, pile = set(), [depart["HYBAS_ID"]]
    while pile:
        h = pile.pop()
        if h in vus:
            continue
        vus.add(h)
        pile += enfants.get(h, [])
    return depart, gdf[gdf["HYBAS_ID"].isin(vus)].copy()


if __name__ == "__main__":
    cfg = charger_config()
    geo = cfg.get("geo", {})
    niveau = int(geo.get("niveau_hybas", 8))
    racine = geo.get("racine", cfg["chemins"]["raw_hydrosheds"])
    sortie = Path(geo.get("sortie", "data/interim/geo"))
    creer_dossier(sortie)
    creer_dossier("reports/figures")

    lon, lat = coord_station(cfg)
    pt = Point(lon, lat)
    log.info("Station %s : lon=%.5f lat=%.5f", cfg["station"]["code"], lon, lat)

    # --- Bassin versant ---
    niv, f_bas = trouver_hybas(racine, niveau)
    log.info("Lecture de %s (peut prendre un moment)", f_bas.name)
    gdf = gpd.read_file(f_bas)
    depart, amont = bassin_amont(gdf, pt)
    bassin = amont.dissolve()[["geometry"]]
    bassin["code_station"] = cfg["station"]["code"]
    bassin["niveau_hybas"] = niv
    surface_km2 = float(bassin.to_crs(CRS_M).geometry.area.sum() / 1e6)
    bbox = [float(x) for x in bassin.total_bounds]  # lon_min, lat_min, lon_max, lat_max
    bassin.to_file(sortie / "bassin.geojson", driver="GeoJSON")
    log.info("Bassin : %d polygones, %.0f km2", len(amont), surface_km2)

    # --- Réseau hydrographique ---
    f_riv = trouver_rivers(racine)
    riv = gpd.read_file(f_riv, bbox=tuple(bbox))
    geom_bassin = bassin.geometry.iloc[0]
    riv = riv[riv.intersects(geom_bassin)]
    colonnes = [c for c in ["HYRIV_ID", "ORD_STRA", "DIS_AV_CMS", "LENGTH_KM", "geometry"] if c in riv.columns]
    riv = riv[colonnes].copy()
    riv.to_file(sortie / "reseau.geojson", driver="GeoJSON")
    log.info("Réseau : %d tronçons", len(riv))

    # --- Contrôles de cohérence ---
    controle = {"up_area_hydrobasins_km2": float(depart.get("UP_AREA", float("nan")))}
    riv_m = riv.to_crs(CRS_M)
    pt_m = gpd.GeoSeries([pt], crs=4326).to_crs(CRS_M).iloc[0]
    dist = riv_m.distance(pt_m)
    proches = riv_m[dist < 500]
    if "DIS_AV_CMS" in riv_m.columns and not riv_m.empty:
        ligne = proches.loc[proches["DIS_AV_CMS"].idxmax()] if not proches.empty else riv_m.loc[dist.idxmin()]
        controle["debit_moyen_hydrorivers_m3s"] = float(ligne["DIS_AV_CMS"])
        controle["distance_troncon_station_m"] = float(dist.loc[ligne.name])
    controle["debit_moyen_mesure_hubeau_m3s"] = 180.7

    resume = {"station": cfg["station"]["code"], "niveau_hybas": niv,
              "nb_polygones": int(len(amont)), "surface_calculee_km2": round(surface_km2, 1),
              "bbox_lon_lat": bbox, "controles": controle}
    (sortie / "resume_geo.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resume, indent=2, ensure_ascii=False))

    # --- Figure pour le rapport ---
    fig, ax = plt.subplots(figsize=(7, 7))
    bassin.plot(ax=ax, color="#DCE8FA", edgecolor="#0B3C8C")
    if "ORD_STRA" in riv.columns:
        riv.plot(ax=ax, linewidth=riv["ORD_STRA"] * 0.35, color="#1B6FB5")
    ax.plot(lon, lat, "r*", markersize=14, label="Station " + cfg["station"]["code"])
    ax.set_title("Bassin versant amont - Isère à Grenoble (HydroSHEDS niveau %d)" % niv)
    ax.legend()
    fig.savefig("reports/figures/bassin.png", dpi=150, bbox_inches="tight")
    log.info("Figure : reports/figures/bassin.png")