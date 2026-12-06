"""Encodeurs de séries temporelles (un par modalité)."""
from torch import nn


class GRUEncoder(nn.Module):
    """Série (B, L, f) -> représentation (B, d)."""

    def __init__(self, in_dim, d, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(in_dim, d, batch_first=True)
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, d))

    def forward(self, x):
        _, h = self.gru(x)
        return self.proj(h[-1])
