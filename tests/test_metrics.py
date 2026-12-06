import numpy as np

from metrics import calculer


def test_persistance_parfaite_si_debit_constant():
    q = np.full(10, 100.0)
    y = np.tile(q[:, None], (1, 3))
    r = calculer(y, q, np.zeros((10, 3)), seuil=150.0)
    assert r["rmse_moy"] == 0.0
    assert np.isnan(r["rmse_crue_moy"])        # aucune crue : pas de métrique de crue


def test_rmse_et_crues():
    q = np.array([100.0, 100.0, 100.0, 100.0])
    y = np.array([[100.0] * 3, [100.0] * 3, [200.0] * 3, [300.0] * 3])
    r = calculer(y, q, np.zeros((4, 3)), seuil=150.0)
    assert r["n_crue_p1"] == 2
    assert abs(r["rmse_crue_p1"] - np.sqrt((100 ** 2 + 200 ** 2) / 2)) < 1e-9


def test_variation_predite_appliquee_en_log():
    q = np.array([100.0, 200.0])
    y = q[:, None] * np.exp(0.1) * np.ones((2, 3))
    r = calculer(y, q, np.full((2, 3), 0.1), seuil=1e9)
    assert r["rmse_moy"] < 1e-9
