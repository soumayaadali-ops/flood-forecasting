import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pystac_client import Client
from shapely.geometry import mapping, shape

from utils import charger_config, creer_dossier, get_logger

log = get_logger("collecte_satellite")
CRS_M = 2154  # Lambert-93

SOURCES = {
    "S2": {"url": "https://earth-search.aws.element84.com/v1", "collection": "sentinel-2-l2a"},
    "S1": {"url": "https://planetarycomputer.microsoft.com/api/stac/v1", "collection": "sentinel-1-grd"},
}


def lister_scenes(capteur, geom, annee_debut, annee_fin, debut, fin):
    """Liste les scènes d'un capteur, année par année (requêtes plus légères)."""
    src = SOURCES[capteur]
    client = Client.open(src["url"])
    lignes = []
    for annee in range(annee_debut, annee_fin + 1):
        plage = f"{max(debut, f'{annee}-01-01')}/{min(fin, f'{annee}-12-31')}"
        try:
            recherche = client.search(collections=[src["collection"]],
                                      intersects=mapping(geom), datetime=plage)
            items = list(recherche.items())
        except Exception as e:
            log.error("%s %s : recherche échouée (%s)", capteur, annee, e)
            continue
        log.info("%s %s : %d scènes", capteur, annee, len(items))
        for it in items:
            p = it.properties
            lignes.append({
                "capteur": capteur,
                "id_image": it.id,
                "date": pd.to_datetime(it.datetime, utc=True),
                "plateforme": p.get("platform", ""),
                "nuages_scene": p.get("eo:cloud_cover"),
                "orbite": p.get("sat:orbit_state", ""),
                "orbite_relative": p.get("sat:relative_orbit", ""),
                "geometry": shape(it.geometry),
            })
    return lignes


def couverture(gdf_scenes, bassin_m):
    """Fraction du bassin couverte par l'emprise de chaque scène."""
    emp = gdf_scenes.to_crs(CRS_M)
    aire = bassin_m.area
    return emp.geometry.intersection(bassin_m).area / aire


def resume_jours(gdf, bassin_m, nuages_max, couv_min):
    """Une ligne par (capteur, jour) : couverture cumulée du bassin et nuages."""
    lignes = []
    aire = bassin_m.area
    for (capteur, jour), g in gdf.groupby(["capteur", "jour"]):
        union = g.to_crs(CRS_M).geometry.union_all().intersection(bassin_m)
        c = union.area / aire
        poids = g["couverture_bassin"].clip(lower=1e-9)
        nuages = (g["nuages_scene"].astype(float) * poids).sum() / poids.sum() \
            if g["nuages_scene"].notna().any() else float("nan")
        utilisable = c >= couv_min and (capteur == "S1" or nuages <= nuages_max)
        lignes.append({"capteur": capteur, "jour": jour, "nb_scenes": len(g),
                       "couverture_bassin": round(float(c), 3),
                       "nuages_moyens": round(float(nuages), 1) if nuages == nuages else None,
                       "utilisable": bool(utilisable)})
    return pd.DataFrame(lignes)


def statistiques(jours):
    stats = {}
    for capteur, g in jours.groupby("capteur"):
        g = g.copy()
        g["jour"] = pd.to_datetime(g["jour"])
        util = g[g["utilisable"]].sort_values("jour")
        ecarts = util["jour"].diff().dt.days.dropna()
        stats[capteur] = {
            "jours_avec_acquisition": int(len(g)),
            "jours_utilisables": int(len(util)),
            "part_utilisable": round(len(util) / max(len(g), 1), 3),
            "ecart_median_jours": float(ecarts.median()) if len(ecarts) else None,
            "ecart_moyen_jours": round(float(ecarts.mean()), 1) if len(ecarts) else None,
            "ecart_max_jours": float(ecarts.max()) if len(ecarts) else None,
            "premiere_date": str(g["jour"].min().date()),
            "derniere_date": str(g["jour"].max().date()),
            "utilisables_par_an": {str(k): int(v) for k, v in util.groupby(util["jour"].dt.year).size().items()},
        }
    return stats


if __name__ == "__main__":
    cfg = charger_config()
    sat = cfg.get("satellite", {})
    nuages_max = float(sat.get("nuages_max", 30))
    couv_min = float(sat.get("couverture_min", 0.8))
    debut = sat.get("debut", "2015-07-01")
    fin = sat.get("fin", "2026-10-31")
    capteurs = sat.get("capteurs", ["S2", "S1"])
    chemin_bassin = Path(cfg.get("geo", {}).get("sortie", "data/interim/geo")) / "bassin.geojson"

    bassin = gpd.read_file(chemin_bassin).to_crs(4326)
    bassin_m = bassin.to_crs(CRS_M).geometry.iloc[0]
    geom_recherche = bassin.geometry.iloc[0].simplify(0.005)  # requête plus légère
    log.info("Bassin lu : %.0f km2", bassin_m.area / 1e6)

    toutes = []
    for c in capteurs:
        toutes += lister_scenes(c, geom_recherche, int(debut[:4]), int(fin[:4]), debut, fin)
    if not toutes:
        raise SystemExit("Aucune scène trouvée : vérifier la connexion et les logs ci-dessus.")

    gdf = gpd.GeoDataFrame(toutes, geometry="geometry", crs=4326)
    gdf["jour"] = gdf["date"].dt.date
    gdf["couverture_bassin"] = couverture(gdf, bassin_m).round(3)
    gdf = gdf[gdf["couverture_bassin"] > 0].copy()  # écarte les scènes qui touchent à peine

    creer_dossier("data/metadata")
    scenes = gdf.drop(columns="geometry")
    scenes.to_csv("data/metadata/catalogue_sentinel.csv", index=False)
    jours = resume_jours(gdf, bassin_m, nuages_max, couv_min)
    jours.to_csv("data/metadata/catalogue_sentinel_jours.csv", index=False)

    stats = statistiques(jours)
    stats["parametres"] = {"nuages_max": nuages_max, "couverture_min": couv_min,
                           "periode": [debut, fin]}
    Path("data/metadata/stats_catalogue.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    log.info("Catalogue : %d scènes, %d jours -> data/metadata/", len(scenes), len(jours))