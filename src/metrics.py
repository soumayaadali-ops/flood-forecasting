"""Métriques de prévision en m3/s (numpy pur)."""
import numpy as np


def _rmse(obs, sim):
    return float(np.sqrt(np.mean((obs - sim) ** 2)))


def calculer(y_raw, q_t, y_hat, seuil, horizons=(1, 2, 3)):
    """y_raw : débits observés (N, H) ; q_t : débit du jour (N,) ; y_hat : variation prédite du log-débit (N, H)."""
    y_raw = np.asarray(y_raw, dtype=float)
    q_t = np.asarray(q_t, dtype=float)
    sim = q_t[:, None] * np.exp(np.asarray(y_hat, dtype=float))
    crue = y_raw > seuil
    out = {}
    for k, h in enumerate(horizons):
        o, s = y_raw[:, k], sim[:, k]
        den = float(np.sum((o - o.mean()) ** 2))
        out[f"rmse_p{h}"] = _rmse(o, s)
        out[f"mae_p{h}"] = float(np.mean(np.abs(o - s)))
        out[f"nse_p{h}"] = 1.0 - float(np.sum((o - s) ** 2)) / den if den > 0 else float("nan")
        out[f"rmse_crue_p{h}"] = _rmse(o[crue[:, k]], s[crue[:, k]]) if crue[:, k].any() else float("nan")
        out[f"n_crue_p{h}"] = int(crue[:, k].sum())
    for nom in ("rmse", "mae", "nse", "rmse_crue"):
        vals = [out[f"{nom}_p{h}"] for h in horizons]
        out[f"{nom}_moy"] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
    return out
