# Ported from the author's open_window_learning release e669a2b (2026-12-04).
"""Checkpoint-compatible prediction head."""

from torch import Tensor, nn
from torch.nn import functional as F


class PredictionHead(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int) -> None:
        super().__init__()
        self.linear_in = nn.Linear(in_features, hidden)
        self.linear_out = nn.Linear(hidden, out_features)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_out(F.silu(self.linear_in(x)))
