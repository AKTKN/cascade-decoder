# Ported from the author's open_window_learning release e669a2b (2026-12-04).
"""Visible-only virtual-gap residual CNN for finite open windows.

The open MWPM solution supplies an estimated terminal syndrome, never the
actual terminal record. A CNN corrects a calibrated fixed-sector logit using
the visible history and this deterministic estimate. The resulting scalar is
trained against eventual closed-decoder failure, so it includes hidden-sector
uncertainty without identifying a MAP sector with the full belief state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import logit
import torch
from torch import nn
from torch.nn import functional as F

from .model_large import TimeChannelCNN, TimeChannelConfig


@dataclass(frozen=True)
class HybridConfig:
    distance: int = 11
    max_rounds: int = 11
    channels: int = 32
    blocks: int = 6
    hidden_bits: int = 60
    hidden_plane: bool = True
    z_only: bool = False


def online_context(memory, scores, selection=None):
    """Return [known p,L,virtual gap,root weight,root density,root bits].

    ``scores`` must come from visible-only VirtualPrior or LargeCaliper.
    Hidden truth, logical outcomes, and labels are deliberately not accepted.
    ``selection`` optionally slices score arrays before constructing context.
    """
    def take(name):
        value = np.asarray(scores[name])
        return value if selection is None else value[selection]
    gap = take("virtual_gap").astype(np.float32)
    weight = take("root_weight").astype(np.float32)
    root = take("root_hidden").astype(np.uint64)
    if root.ndim != 1 or gap.shape != root.shape or weight.shape != root.shape:
        raise ValueError("online features must be aligned one-dimensional arrays")
    if memory.nh > 63:
        raise ValueError("this compact root representation supports at most 63 hidden bits")
    hidden = ((root[:, None] >> np.arange(memory.nh, dtype=np.uint64)) & 1).astype(np.float32)
    scalars = np.column_stack([
        np.full(len(gap), logit(memory.p)),
        np.full(len(gap), memory.rounds / memory.distance),
        gap / 10., weight / 50., hidden.mean(1),
    ]).astype(np.float32)
    return np.concatenate([scalars, hidden], axis=1)


class VirtualResidualCNN(nn.Module):
    def __init__(self, config=None, *, hidden_coords, initial_fits=None):
        super().__init__()
        self.config = config or HybridConfig()
        c = self.config
        coordinates = torch.as_tensor(hidden_coords, dtype=torch.long)
        if tuple(coordinates.shape) != (c.hidden_bits, 2):
            raise ValueError("ordered terminal check coordinates are required")
        base_config = TimeChannelConfig(distance=c.distance, max_rounds=c.max_rounds,
                                       channels=c.channels, blocks=c.blocks,
                                       scalar_dim=5, hidden_bits=c.hidden_bits)
        self.backbone = TimeChannelCNN(base_config, hidden_coords=hidden_coords)
        self.estimated_boundary = nn.Conv2d(1, c.channels, 1, bias=False) if c.hidden_plane else None
        self.register_buffer("prior_slope", torch.ones(c.max_rounds + 1))
        self.register_buffer("prior_intercept", torch.zeros(c.max_rounds + 1))
        if initial_fits:
            for length, fit in initial_fits.items():
                self.prior_slope[int(length)] = float(fit["slope"])
                self.prior_intercept[int(length)] = float(fit["intercept"])
        # The starting model is precisely the calibrated virtual-gap prior.
        nn.init.zeros_(self.backbone.risk_head.linear_out.weight)
        nn.init.zeros_(self.backbone.risk_head.linear_out.bias)

    def forward(self, tokens, scalar_features, *, open_boundary=True):
        c, b = self.config, self.backbone
        if not open_boundary:
            raise ValueError("the hybrid model accepts open-window inputs only")
        if tuple(scalar_features.shape) != (len(tokens), 5 + c.hidden_bits):
            raise ValueError("hybrid online context has incorrect shape")
        if c.z_only:
            tokens = tokens.clone()
            tokens[(tokens == 2) | (tokens == 3)] = 4
        length = tokens.shape[1] - 1
        if torch.any(torch.abs(scalar_features[:, 1] - length / c.distance) > 1e-6):
            raise ValueError("context window length differs from visible token history")
        x = b.temporal_projection(b.encode(tokens))
        if self.estimated_boundary is not None:
            root = scalar_features[:, 5:]
            if torch.any((root != 0) & (root != 1)):
                raise ValueError("estimated boundary entries must be binary")
            plane = torch.zeros((len(tokens), 1, c.distance + 1, c.distance + 1),
                                dtype=x.dtype, device=x.device)
            plane[:, 0, b.hidden_coords[:, 0], b.hidden_coords[:, 1]] = 2 * root - 1
            x = x + self.estimated_boundary(plane)
        for block in b.blocks:
            x = block(x)
        hidden = b.hidden_aux(x).squeeze(1)
        data = b.scatter(F.silu(b.scatter_norm(x)))
        context = torch.cat([(data * b.logical_mask[None, None]).sum((-1, -2)),
                             data.mean((-1, -2)), scalar_features[:, :5]], dim=1)
        residual = b.risk_head(context).squeeze(1)
        prior = self.prior_intercept[length] - self.prior_slope[length] * (10 * scalar_features[:, 2])
        return dict(risk_logit=prior + residual, residual_logit=residual,
                    prior_logit=prior, features=context,
                    hidden_logits=hidden[:, b.hidden_coords[:, 0], b.hidden_coords[:, 1]])

    def configuration(self):
        return asdict(self.config)
