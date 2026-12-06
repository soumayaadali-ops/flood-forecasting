"""Modules de fusion, même interface : forward(h_debit, h_meteo, m_debit, m_meteo) -> (z, info)."""
import torch
from torch import nn


class Absent(nn.Module):
    """Jeton d'absence appris : remplace la représentation d'une modalité absente (masque = 0)."""

    def __init__(self, d):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(d))

    def forward(self, h, m):
        m = m.unsqueeze(-1)
        return m * h + (1.0 - m) * self.a


class ConcatFusion(nn.Module):
    """Fusion simple : concaténation des représentations puis couche dense."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.abs_t, self.abs_c = Absent(d), Absent(d)
        self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout))

    def forward(self, h_t, h_c, m_t, m_c):
        h_t, h_c = self.abs_t(h_t, m_t), self.abs_c(h_c, m_c)
        return self.mlp(torch.cat([h_t, h_c], dim=-1)), {}


class FilmGateFusion(nn.Module):
    """Fusion retenue : la météo module la série (FiLM), une porte apprise (GMU) choisit la part de modulation.

    (gamma, beta) = Linear(h_c) ; h_mod = (1 + gamma) * h_t + beta
    g = sigmoid(W [h_t ; h_c]) ; z = (1 - g) * h_t + g * h_mod
    Initialisation de FiLM à l'identité : au départ le modèle équivaut à la série seule.
    """

    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.abs_t, self.abs_c = Absent(d), Absent(d)
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.gate = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_t, h_c, m_t, m_c):
        h_t, h_c = self.abs_t(h_t, m_t), self.abs_c(h_c, m_c)
        dgamma, beta = self.film(h_c).chunk(2, dim=-1)
        h_mod = (1.0 + dgamma) * h_t + beta
        g = torch.sigmoid(self.gate(torch.cat([h_t, h_c], dim=-1)))
        z = (1.0 - g) * h_t + g * h_mod
        return self.drop(z), {"gate": g.detach()}
