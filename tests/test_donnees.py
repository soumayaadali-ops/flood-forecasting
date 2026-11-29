import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fusion import nom_split

CFG = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
DS, QUAL = CFG["dataset"], CFG["qualite"]
HMAX = max(DS["horizons"])


@pytest.fixture(scope="module")
def df():
    chemin = os.environ.get("DATASET")
    if not chemin:
        for c in ["data/processed/dataset_jour.csv", "data/sample/dataset_sample.csv"]:
            if Path(c).exists():
                chemin = c
                break
    if not chemin:
        pytest.skip("Aucun jeu de données trouvé")
    return pd.read_csv(chemin, parse_dates=["date"])


def test_schema(df):
    attendues = {"date", "q_m3s", "precip_mm", "neige_cm", "temp_c", "tau_s1", "m_s1",
                 "tau_s2", "m_s2", "split"} | {f"y_p{k}" for k in DS["horizons"]}
    assert attendues <= set(df.columns)
    for c in ["q_m3s", "precip_mm", "neige_cm", "temp_c"]:
        assert pd.api.types.is_numeric_dtype(df[c]), c


def test_cles_uniques_et_continuite(df):
    assert df["date"].is_unique                      # pas de doublon
    for nom, g in df.groupby("split"):
        ecarts = g.sort_values("date")["date"].diff().dropna()
        assert (ecarts == pd.Timedelta(days=1)).all(), f"trou de dates dans {nom}"


def test_valeurs_manquantes_et_aberrantes(df):
    assert df["q_m3s"].notna().all()
    assert df[["precip_mm", "neige_cm", "temp_c"]].isna().mean().max() <= QUAL["max_part_manquante_meteo"]
    assert df["q_m3s"].between(QUAL["q_min"], QUAL["q_max"]).all()
    assert (df["precip_mm"].dropna() >= 0).all()


@pytest.mark.parametrize("cap", ["s1", "s2"])
def test_coherence_inter_modalites(df, cap):
    tau, m = df[f"tau_{cap}"], df[f"m_{cap}"]
    assert set(m.unique()) <= {0, 1}
    valide = m == 1
    assert (tau[valide].notna() & (tau[valide] <= DS["tau_max"])).all()
    # l'absence d'image valide est explicitement marquée (m = 0)
    assert ((tau[~valide].isna()) | (tau[~valide] > DS["tau_max"])).all()
    # causalité : toute image utilisée est antérieure à la date de prévision
    assert (tau.dropna() >= 1).all()


def test_pas_de_fuite_train_val_test(df):
    recalcule = nom_split(df["date"], DS["train_fin"], DS["val_fin"])
    assert (df["split"].values == recalcule).all()
    bornes = {s: (g["date"].min(), g["date"].max()) for s, g in df.groupby("split")}
    ordre = [s for s in ["train", "val", "test"] if s in bornes]
    for a, b in zip(ordre, ordre[1:]):
        # la cible de la dernière ligne de a ne dépasse pas le début de b
        assert bornes[a][1] + pd.Timedelta(days=HMAX) < bornes[b][0]