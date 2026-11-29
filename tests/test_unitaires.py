import numpy as np
import pandas as pd

from fusion import age_derniere_image, nom_split


def test_age_strictement_anterieur():
    dates = pd.to_datetime(["2023-12-31", "2024-01-01", "2024-01-02", "2024-01-06"])
    tau = age_derniere_image(["2024-01-01", "2024-01-05"], dates)
    assert np.isnan(tau[0])
    assert np.isnan(tau[1])      # une image du même jour n'est pas utilisée
    assert tau[2] == 1
    assert tau[3] == 1


def test_split_chronologique():
    d = pd.to_datetime(["2020-12-31", "2021-01-01", "2022-12-31", "2023-01-01"])
    assert list(nom_split(d, "2020-12-31", "2022-12-31")) == ["train", "val", "val", "test"]