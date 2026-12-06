"""Dataset multimodal pour la prévision du débit (série de débit + météo)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MODALITES = ("debit", "meteo")


def _features(df):
    q = df["q_m3s"].to_numpy(dtype=float)
    logq = np.log(q)
    dlogq = np.diff(logq, prepend=logq[0])
    ang = 2 * np.pi * df["date"].dt.day_of_year.to_numpy(dtype=float) / 365.25
    debit = np.stack([logq, dlogq, np.sin(ang), np.cos(ang)], axis=1)
    meteo = np.stack([np.log1p(df["precip_mm"].clip(lower=0).to_numpy(dtype=float)),
                      np.log1p(df["neige_cm"].clip(lower=0).to_numpy(dtype=float)),
                      df["temp_c"].to_numpy(dtype=float)], axis=1)
    return {"debit": debit, "meteo": meteo}


def calculer_stats(feats):
    stats = {}
    for m, x in feats.items():
        mu, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        if m == "debit":            # sin et cos restent inchangés
            mu[2:], sd[2:] = 0.0, 1.0
        stats[m] = (mu, np.where(sd < 1e-8, 1.0, sd))
    return stats


class Jitter:
    """Bruit gaussien léger, appliqué uniquement à l'entraînement."""

    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, x):
        return x + torch.randn_like(x) * self.sigma


class FloodDataset(Dataset):
    def __init__(self, csv_path, split, L=30, horizons=(1, 2, 3), stats=None, transforms=None, tau_max=15):
        df = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date")
        df = df[df["split"] == split].reset_index(drop=True)
        if len(df) < L:
            raise ValueError(f"Ensemble '{split}' trop court pour une fenêtre de {L} jours")
        self.L, self.horizons, self.tf = L, tuple(horizons), transforms or {}
        feats = _features(df)
        if stats is None:
            if split != "train":
                raise ValueError("Les statistiques de normalisation doivent venir du train")
            stats = calculer_stats(feats)
        self.stats = stats
        self.x = {m: np.nan_to_num((feats[m] - stats[m][0]) / stats[m][1]).astype(np.float32) for m in MODALITES}
        self.dates = df["date"].dt.strftime("%Y-%m-%d").to_numpy()
        self.q_t = df["q_m3s"].to_numpy(dtype=np.float32)
        self.y_raw = np.stack([df[f"y_p{k}"].to_numpy(dtype=np.float32) for k in self.horizons], axis=1)
        self.y = (np.log(self.y_raw) - np.log(self.q_t)[:, None]).astype(np.float32)
        aux = []
        for cap in ("s1", "s2"):
            aux.append(df[f"m_{cap}"].to_numpy(dtype=np.float32))
            aux.append((df[f"tau_{cap}"].fillna(tau_max).clip(upper=tau_max) / tau_max).to_numpy(dtype=np.float32))
        self.aux = np.stack(aux, axis=1)    # [m_s1, tau_s1, m_s2, tau_s2] : réservé à la Tâche 5

    def __len__(self):
        return len(self.dates) - self.L + 1

    def __getitem__(self, i):
        t = i + self.L - 1
        inputs = {m: torch.from_numpy(self.x[m][i:t + 1].copy()) for m in MODALITES}
        mask = {m: torch.tensor(1.0) for m in MODALITES}
        for m, f in self.tf.items():
            inputs[m] = f(inputs[m])
        return {"inputs": inputs, "mask": mask, "y": torch.from_numpy(self.y[t]),
                "q_t": torch.tensor(self.q_t[t]), "y_raw": torch.from_numpy(self.y_raw[t]),
                "aux": torch.from_numpy(self.aux[t]), "date": str(self.dates[t])}


def collate_multimodal(batch):
    """Empile par modalité. Une modalité absente (None) devient zéro avec masque 0.
    Les fenêtres ont une longueur fixe : aucun padding n'est nécessaire."""
    inputs, masks = {}, {}
    for m in MODALITES:
        ref = next((b["inputs"][m] for b in batch if b["inputs"].get(m) is not None), None)
        if ref is None:
            raise ValueError(f"Modalité '{m}' absente de tout le batch")
        xs, ms = [], []
        for b in batch:
            x = b["inputs"].get(m)
            if x is None:
                xs.append(torch.zeros_like(ref))
                ms.append(0.0)
            else:
                xs.append(x)
                ms.append(float(b["mask"][m]))
        inputs[m], masks[m] = torch.stack(xs), torch.tensor(ms)
    out = {k: torch.stack([b[k] for b in batch]) for k in ("y", "q_t", "y_raw", "aux")}
    out.update({"inputs": inputs, "mask": masks, "date": [b["date"] for b in batch]})
    return out


def construire_datasets(cfg, chemin=None):
    """Train / val / test à partir des fichiers du pipeline. Statistiques calculées sur le train."""
    if chemin is None:
        chemin = next((c for c in ("data/processed/dataset_jour.csv", "data/sample/dataset_sample.csv")
                       if Path(c).exists()), None)
        if chemin is None:
            raise FileNotFoundError("Aucun jeu de données : lancer python src/pipeline.py")
    ds = cfg["dataset"]
    L = cfg.get("train", {}).get("fenetre", 30)
    train = FloodDataset(chemin, "train", L, ds["horizons"], transforms={"meteo": Jitter(0.05)}, tau_max=ds["tau_max"])
    val = FloodDataset(chemin, "val", L, ds["horizons"], stats=train.stats, tau_max=ds["tau_max"])
    test = FloodDataset(chemin, "test", L, ds["horizons"], stats=train.stats, tau_max=ds["tau_max"])
    return train, val, test
