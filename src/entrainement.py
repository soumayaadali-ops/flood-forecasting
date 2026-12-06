"""Fonctions d'entraînement et de prédiction (sans MLflow, utilisables par les tests)."""
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataio.dataset import collate_multimodal
from metrics import calculer


def fixer_graine(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)     # résultats reproductibles sur CPU


def charger(ds, batch, shuffle, graine=0):
    g = torch.Generator()
    g.manual_seed(graine)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, collate_fn=collate_multimodal,
                      generator=g if shuffle else None)


def dropout_modalites(mask, p):
    """Retire la météo avec probabilité p, le débit avec p/2, jamais les deux à la fois."""
    b = mask["debit"].shape[0]
    m_c = (torch.rand(b) >= p).float()
    m_t = (torch.rand(b) >= p / 2).float()
    m_t = torch.where(m_c == 0, torch.ones_like(m_t), m_t)
    return {"debit": mask["debit"] * m_t, "meteo": mask["meteo"] * m_c}


def perte_totale(sortie, batch, mask, seuil, t, lambda_aux):
    y = batch["y"]
    w = 1.0 + t["alpha_crue"] * (batch["y_raw"] > seuil).float()      # les crues pèsent plus
    base = (F.huber_loss(sortie["y"], y, reduction="none", delta=t["huber_delta"]) * w).mean()
    if lambda_aux <= 0 or not sortie["aux"]:
        return base
    aux = 0.0
    for a, m in zip(sortie["aux"], (mask["debit"], mask["meteo"])):
        l_k = F.huber_loss(a, y, reduction="none", delta=t["huber_delta"]).mean(dim=1)
        aux = aux + (l_k * m).sum() / m.sum().clamp(min=1.0)
    return base + lambda_aux * aux


def creer_optimiseur(model, t):
    enc = [p for n, p in model.named_parameters() if n.startswith("enc_")]
    autres = [p for n, p in model.named_parameters() if not n.startswith("enc_")]
    groupes = [{"params": enc, "lr": t["lr_encodeurs"]}, {"params": autres, "lr": t["lr_fusion"]}]
    return torch.optim.AdamW(groupes, weight_decay=t["weight_decay"])


def entrainer_epoque(model, loader, opt, seuil, t, exp_cfg):
    model.train()
    total, n = 0.0, 0
    p = exp_cfg.get("modality_dropout", 0.0)
    for b in loader:
        mask = dropout_modalites(b["mask"], p) if p > 0 else b["mask"]
        sortie = model(b["inputs"], mask)
        perte = perte_totale(sortie, b, mask, seuil, t, exp_cfg.get("lambda_aux", 0.0))
        opt.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
        opt.step()
        total += perte.item() * len(b["y"])
        n += len(b["y"])
    return total / n


@torch.no_grad()
def predire(model, loader, masquer=()):
    model.eval()
    ys, qs, yr, gates = [], [], [], []
    for b in loader:
        mask = {k: v.clone() for k, v in b["mask"].items()}
        for m in masquer:
            mask[m] = torch.zeros_like(mask[m])
        sortie = model(b["inputs"], mask)
        ys.append(sortie["y"].numpy())
        qs.append(b["q_t"].numpy())
        yr.append(b["y_raw"].numpy())
        if sortie["gate"] is not None:
            gates.append(sortie["gate"].mean(dim=1).numpy())
    return {"y_hat": np.concatenate(ys), "q_t": np.concatenate(qs), "y_raw": np.concatenate(yr),
            "gate_moyen": float(np.concatenate(gates).mean()) if gates else float("nan")}


def evaluer(model, loader, seuil, horizons, masquer=()):
    p = predire(model, loader, masquer)
    return calculer(p["y_raw"], p["q_t"], p["y_hat"], seuil, horizons)
