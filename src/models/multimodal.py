"""Assemble encodeurs + fusion + tête à partir de la configuration."""
from torch import nn

from .encoders import GRUEncoder
from .fusion import ConcatFusion, FilmGateFusion

IN_DIM = {"debit": 4, "meteo": 3}
TYPES = ("unimodal_debit", "unimodal_meteo", "fusion_simple", "fusion_retenue")


def _tete(d, n_h, dropout):
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_h))


class ModeleMultimodal(nn.Module):
    def __init__(self, type_modele, d=32, dropout=0.1, n_horizons=3):
        super().__init__()
        if type_modele not in TYPES:
            raise ValueError(f"Type de modèle inconnu : {type_modele}")
        self.type = type_modele
        if type_modele in ("unimodal_debit", "fusion_simple", "fusion_retenue"):
            self.enc_debit = GRUEncoder(IN_DIM["debit"], d, dropout)
        if type_modele in ("unimodal_meteo", "fusion_simple", "fusion_retenue"):
            self.enc_meteo = GRUEncoder(IN_DIM["meteo"], d, dropout)
        if type_modele == "fusion_simple":
            self.fusion = ConcatFusion(d, dropout)
        if type_modele == "fusion_retenue":
            self.fusion = FilmGateFusion(d, dropout)
            self.aux_debit = nn.Linear(d, n_horizons)   # pertes auxiliaires unimodales
            self.aux_meteo = nn.Linear(d, n_horizons)
        self.head = _tete(d, n_horizons, dropout)

    def forward(self, inputs, mask):
        if self.type == "unimodal_debit":
            return {"y": self.head(self.enc_debit(inputs["debit"])), "aux": [], "gate": None}
        if self.type == "unimodal_meteo":
            return {"y": self.head(self.enc_meteo(inputs["meteo"])), "aux": [], "gate": None}
        h_t = self.enc_debit(inputs["debit"])
        h_c = self.enc_meteo(inputs["meteo"])
        z, info = self.fusion(h_t, h_c, mask["debit"], mask["meteo"])
        aux = [self.aux_debit(h_t), self.aux_meteo(h_c)] if self.type == "fusion_retenue" else []
        return {"y": self.head(z), "aux": aux, "gate": info.get("gate")}


def construire_modele(exp_cfg, mcfg, n_horizons=3):
    return ModeleMultimodal(exp_cfg["type"], mcfg["d"], mcfg["dropout"], n_horizons)


def compter_parametres(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
