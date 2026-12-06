from torch.utils.data import DataLoader

from dataio.dataset import collate_multimodal, construire_datasets
from utils import charger_config

if __name__ == "__main__":
    cfg = charger_config()
    train, val, test = construire_datasets(cfg)
    for nom, ds in (("train", train), ("val", val), ("test", test)):
        print(f"{nom:5s} : {len(ds)} échantillons, du {ds.dates[ds.L - 1]} au {ds.dates[-1]}")
    b = next(iter(DataLoader(train, batch_size=8, shuffle=False, collate_fn=collate_multimodal)))
    for m, x in b["inputs"].items():
        print("entrée", m, tuple(x.shape), "| masque", tuple(b["mask"][m].shape))
    print("cible y", tuple(b["y"].shape), "| q_t", tuple(b["q_t"].shape), "| dates", b["date"][:2])
    print("exemple : q_t =", float(b["q_t"][0]), "m3/s ; y_raw =", [round(float(v), 1) for v in b["y_raw"][0]])