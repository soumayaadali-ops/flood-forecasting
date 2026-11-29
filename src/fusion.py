import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils import charger_config, creer_dossier, get_logger

log = get_logger("fusion")


def age_derniere_image(jours_images, dates):
    """Age (jours) de la dernière image STRICTEMENT antérieure à chaque date."""
    u = np.sort(pd.to_datetime(pd.Series(jours_images)).values)
    d = pd.DatetimeIndex(dates).values
    idx = np.searchsorted(u, d, side="left") - 1
    tau = np.full(len(d), np.nan)
    ok = idx >= 0
    tau[ok] = (d[ok] - u[idx[ok]]) / np.timedelta64(1, "D")
    return tau


def nom_split(dates, train_fin, val_fin):
    d = pd.DatetimeIndex(dates)
    return np.where(d <= pd.Timestamp(train_fin), "train",
                    np.where(d <= pd.Timestamp(val_fin), "val", "test"))


def construire(cfg):
    ds = cfg["dataset"]
    horizons = ds["horizons"]
    hmax = max(horizons)

    f = sorted(glob.glob(cfg["chemins"]["raw_hubeau"] + "/*QmnJ*.csv"))[-1]
    q = pd.read_csv(f)
    q["date"] = pd.to_datetime(q["date_obs_elab"])
    q = q.drop_duplicates("date").set_index("date").sort_index()
    df = pd.DataFrame({"q_m3s": q["resultat_obs_elab"] / 1000})   # l/s -> m3/s

    met = pd.read_csv("data/interim/meteo_bassin_jour.csv", parse_dates=["time"]).set_index("time")
    met = met[["precipitation_sum", "snowfall_sum", "temperature_2m_mean"]]
    met.columns = ["precip_mm", "neige_cm", "temp_c"]
    df = df.join(met)

    cat = pd.read_csv("data/metadata/catalogue_sentinel_jours.csv", parse_dates=["jour"])
    for cap in ["S1", "S2"]:
        u = cat[(cat["capteur"] == cap) & cat["utilisable"]]["jour"]
        tau = age_derniere_image(u, df.index)
        df[f"tau_{cap.lower()}"] = tau
        df[f"m_{cap.lower()}"] = ((~np.isnan(tau)) & (tau <= ds["tau_max"])).astype(int)

    for k in horizons:
        df[f"y_p{k}"] = df["q_m3s"].shift(-k)

    df["split"] = nom_split(df.index, ds["train_fin"], ds["val_fin"])
    # on écarte les lignes dont la cible tombe dans un autre ensemble (pas de fuite)
    cible = nom_split(df.index + pd.Timedelta(days=hmax), ds["train_fin"], ds["val_fin"])
    df = df[df["split"] == cible].dropna(subset=[f"y_p{k}" for k in horizons])
    df.index.name = "date"
    return df.reset_index()


if __name__ == "__main__":
    cfg = charger_config()
    df = construire(cfg)
    creer_dossier("data/processed")
    creer_dossier("data/sample")
    df.to_csv("data/processed/dataset_jour.csv", index=False)
    # petit échantillon versionné dans Git, utilisé par la CI
    ech = df[(df["date"] >= "2020-10-01") & (df["date"] <= "2023-03-31")]
    ech.to_csv("data/sample/dataset_sample.csv", index=False)

    stats = {"lignes": int(len(df)),
             "par_split": {k: int(v) for k, v in df["split"].value_counts().items()},
             "manquants": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
             "part_image_valide_s1": round(float(df["m_s1"].mean()), 3),
             "part_image_valide_s2": round(float(df["m_s2"].mean()), 3)}
    Path("data/metadata/stats_dataset.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    log.info("Dataset : %d lignes", len(df))