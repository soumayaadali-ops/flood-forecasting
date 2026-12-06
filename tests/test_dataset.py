from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from dataio.dataset import FloodDataset, Jitter, collate_multimodal, construire_datasets

with open("config/config.yaml", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


@pytest.fixture(scope="module")
def jeux():
    chemin = next((c for c in ("data/processed/dataset_jour.csv", "data/sample/dataset_sample.csv")
                   if Path(c).exists()), None)
    if chemin is None:
        pytest.skip("Aucun jeu de données trouvé")
    return construire_datasets(CFG, chemin), chemin


def test_dimensions_du_batch(jeux):
    (train, _, _), _ = jeux
    b = next(iter(DataLoader(train, batch_size=8, collate_fn=collate_multimodal)))
    assert tuple(b["inputs"]["debit"].shape) == (8, train.L, 4)
    assert tuple(b["inputs"]["meteo"].shape) == (8, train.L, 3)
    assert tuple(b["y"].shape) == (8, len(CFG["dataset"]["horizons"]))
    assert tuple(b["mask"]["debit"].shape) == (8,)


def test_ensembles_sans_chevauchement(jeux):
    (train, val, test), _ = jeux
    assert train.dates[-1] < val.dates[0] < val.dates[-1] < test.dates[0]


def test_statistiques_du_train_seulement(jeux):
    (train, val, test), chemin = jeux
    assert val.stats is train.stats and test.stats is train.stats
    with pytest.raises(ValueError):
        FloodDataset(chemin, "val", L=train.L)


def test_modalite_absente_dans_collate(jeux):
    (_, val, _), _ = jeux
    a, b = val[0], val[1]
    b["inputs"]["meteo"], b["mask"]["meteo"] = None, torch.tensor(0.0)
    out = collate_multimodal([a, b])
    assert out["mask"]["meteo"].tolist() == [1.0, 0.0]
    assert float(out["inputs"]["meteo"][1].abs().sum()) == 0.0


def test_augmentation_seulement_a_l_entrainement(jeux):
    (train, val, _), _ = jeux
    assert isinstance(train.tf.get("meteo"), Jitter)
    assert val.tf == {}
    assert torch.equal(val[0]["inputs"]["meteo"], val[0]["inputs"]["meteo"])


def test_cible_coherente_et_causale(jeux):
    (_, val, _), _ = jeux
    a, b = val[0], val[1]
    assert np.allclose(a["y_raw"][0].numpy(), b["q_t"].numpy(), rtol=1e-5)   # le débit à +1 j est celui du lendemain
    assert np.allclose(a["y"].numpy(), np.log(a["y_raw"].numpy()) - np.log(a["q_t"].numpy()), atol=1e-5)