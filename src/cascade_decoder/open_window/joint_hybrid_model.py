# Ported from the author's open_window_learning release e669a2b (2026-12-04).
"""Four-event visible-only risk model with a task-relevant hidden-state head.

M denotes disagreement between the actual terminal syndrome and the root
MWPM estimate. It is used only as an offline training label. At inference,
the model receives precisely the inputs of VirtualResidualCNN.
"""
from __future__ import annotations

import torch
from torch import nn

from .hybrid_model import HybridConfig, VirtualResidualCNN


class JointVirtualResidualCNN(VirtualResidualCNN):
    """Factor P(F,M|V) as P(F|V) P(M|F,V), without independent hidden bits."""

    def __init__(self, config=None, *, hidden_coords, initial_fits=None):
        super().__init__(config, hidden_coords=hidden_coords, initial_fits=initial_fits)
        channels = self.config.channels
        self.hidden_mismatch_head = nn.Sequential(
            nn.Linear(2 * channels + 5, channels), nn.SiLU(), nn.Linear(channels, 2)
        )

    def forward(self, tokens, scalar_features, *, open_boundary=True):
        result = super().forward(tokens, scalar_features, open_boundary=open_boundary)
        logits = self.hidden_mismatch_head(result["features"])
        q = result["risk_logit"].sigmoid()
        a = logits.sigmoid()
        result.update(hidden_mismatch_logits=logits,
                      hidden_failure_fraction=a[:, 1],
                      outside_sector_failure=q * a[:, 1],
                      hidden_mismatch_probability=(1 - q) * a[:, 0] + q * a[:, 1])
        return result
