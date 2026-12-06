from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from dataio.dataset import collate_multimodal, construire_datasets
from entrainement import charger, creer_optimiseur, entrainer_epoque, fixer_graine
from models.multimodal import construire_modele

with open("config/config.yaml", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)
MC, T, NH = CFG["model"], CFG["train"], len(CFG["dataset"]["horizons"])
TYPES = ["unimodal_debit", "unimodal_meteo", "fusion_simple", "fusion_retenue"]
FUSIONS = ["fusion_simple", "fusion_retenue"]


@pytest.fixture(scope="module")
def jeux():
    chemin = next((c for c in ("data/processed/dataset_jour.csv", "data/sample/dataset_sample.csv")
                   if Path(c).exists()), None)
    if chemin is None:
        pytest.skip("Aucun jeu de données trouvé")
    return construire_datasets(CFG, chemin)


def batch_reel(jeux, n=8):
    return next(iter(DataLoader(jeux[0], batch_size=n, collate_fn=collate_multimodal)))


@pytest.mark.parametrize("nom", TYPES)
def test_dimensions(jeux, nom):
    b = batch_reel(jeux)
    out = construire_modele(MC["experiences"][nom], MC, NH)(b["inputs"], b["mask"])
    assert tuple(out["y"].shape) == (8, NH)
    assert torch.isfinite(out["y"]).all()


@pytest.mark.parametrize("nom", FUSIONS)
@pytest.mark.parametrize("absente", ["meteo", "debit"])
def test_modalite_manquante(jeux, nom, absente):
    b = batch_reel(jeux)
    mask = {k: v.clone() for k, v in b["mask"].items()}
    mask[absente] = torch.zeros_like(mask[absente])
    out = construire_modele(MC["experiences"][nom], MC, NH)(b["inputs"], mask)
    assert tuple(out["y"].shape) == (8, NH)
    assert torch.isfinite(out["y"]).all()


def test_surapprentissage_d_un_batch(jeux):
    fixer_graine(0)
    b = batch_reel(jeux, 16)
    model = construire_modele(MC["experiences"]["fusion_retenue"], {**MC, "dropout": 0.0}, NH)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    debut = None
    for _ in range(200):
        perte = torch.nn.functional.mse_loss(model(b["inputs"], b["mask"])["y"], b["y"])
        opt.zero_grad()
        perte.backward()
        opt.step()
        debut = perte.item() if debut is None else debut
    assert perte.item() < 0.3 * debut


def _entrainer_une_epoque(jeux, seed):
    fixer_graine(seed)
    model = construire_modele(MC["experiences"]["fusion_retenue"], MC, NH)
    seuil = float(np.quantile(jeux[0].q_t, T["quantile_crue"]))
    entrainer_epoque(model, charger(jeux[0], T["batch"], True, seed), creer_optimiseur(model, T), seuil, T,
                     MC["experiences"]["fusion_retenue"])
    return model.state_dict()


def test_reproductibilite(jeux):
    a, b = _entrainer_une_epoque(jeux, 3), _entrainer_une_epoque(jeux, 3)
    assert all(torch.equal(a[k], b[k]) for k in a)
