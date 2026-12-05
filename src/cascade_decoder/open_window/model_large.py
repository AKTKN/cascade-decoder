# Ported from the author's open_window_learning release e669a2b (2026-12-04).
"""Finite-window temporal-channel CNN for efficient large-code inference.

This is a new finite-window architecture, not Cascade or Rapids software.
Every observed temporal bit is supplied separately. A learned 1x1 convolution
mixes time channels; subsequent convolutions are spatial. Short histories are
right-aligned so channel age is measured from the current open boundary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import PredictionHead


@dataclass(frozen=True)
class TimeChannelConfig:
    distance: int = 11
    max_rounds: int = 11
    channels: int = 16
    blocks: int = 6
    scalar_dim: int = 2
    hidden_bits: int = 60
    global_pool: bool = True


class SpatialBottleneck(nn.Module):
    def __init__(self, channels, blocks):
        super().__init__()
        inner = channels // 4
        self.norm_reduce = nn.GroupNorm(math.gcd(8, channels), channels)
        self.reduce = nn.Conv2d(channels, inner, 1, bias=False)
        self.norm_conv = nn.GroupNorm(math.gcd(8, inner), inner)
        self.conv = nn.Conv2d(inner, inner, 3, padding=1, bias=False)
        self.norm_restore = nn.GroupNorm(math.gcd(8, inner), inner)
        self.restore = nn.Conv2d(inner, channels, 1, bias=False)
        self.scale = 1 / math.sqrt(2 * blocks)

    def forward(self, x):
        z = self.reduce(F.silu(self.norm_reduce(x)))
        z = self.conv(F.silu(self.norm_conv(z)))
        z = self.restore(F.silu(self.norm_restore(z)))
        return x + self.scale * z


class TimeChannelCNN(nn.Module):
    """CNN accepting the same token grid as OpenWindowCNN, for 1<=L<=max_L.

    Input channels are signed detector values and observed masks for each
    temporal age, two static check-type planes, and the unobserved terminal
    Z/X planes. Actual terminal syndromes are refused by the input encoder.
    Output risk_logit is the physical-risk logit used by large_train.py.
    """
    def __init__(self, config=None, *, hidden_coords=None):
        super().__init__()
        self.config = config or TimeChannelConfig()
        c = self.config
        if c.channels < 4 or c.channels % 4 or c.blocks < 1 or c.max_rounds < 1:
            raise ValueError("invalid channel/block/window dimensions")
        self.temporal_projection = nn.Conv2d(2 * c.max_rounds + 4, c.channels, 1)
        self.blocks = nn.ModuleList(SpatialBottleneck(c.channels, c.blocks) for _ in range(c.blocks))
        self.scatter_norm = nn.GroupNorm(math.gcd(8, c.channels), c.channels)
        self.scatter = nn.Conv2d(c.channels, c.channels, 2, bias=False)
        self.hidden_aux = nn.Conv2d(c.channels, 1, 1)
        logical_mask = torch.zeros(c.distance, c.distance)
        logical_mask[0, :] = 1 / c.distance
        self.register_buffer("logical_mask", logical_mask)
        coordinates = torch.empty((0, 2), dtype=torch.long) if hidden_coords is None else torch.as_tensor(hidden_coords, dtype=torch.long)
        if coordinates.numel() and tuple(coordinates.shape) != (c.hidden_bits, 2):
            raise ValueError("hidden coordinate dimensions do not match")
        self.register_buffer("hidden_coords", coordinates)
        self.context_dim = c.channels * (2 if c.global_pool else 1)
        self.risk_head = PredictionHead(self.context_dim + c.scalar_dim, 2 * c.channels, 1)

    def encode(self, tokens):
        c = self.config
        if tokens.ndim != 4 or tuple(tokens.shape[-2:]) != (c.distance + 1, c.distance + 1):
            raise ValueError("expected tokens [N,L+1,d+1,d+1]")
        length = tokens.shape[1] - 1
        if not 1 <= length <= c.max_rounds:
            raise ValueError("window lies outside configured finite horizon")
        observed, terminal = tokens[:, :-1], tokens[:, -1]
        if torch.any(terminal < 4):
            raise ValueError("actual hidden syndrome is forbidden at open inference")
        mask = observed < 4
        signed = (2 * observed.remainder(2) - 1).float() * mask
        planes = torch.zeros((tokens.shape[0], 2 * c.max_rounds + 4, c.distance + 1, c.distance + 1),
                             dtype=torch.float32, device=tokens.device)
        offset = c.max_rounds - length
        planes[:, offset:c.max_rounds] = signed
        planes[:, c.max_rounds + offset:2 * c.max_rounds] = mask
        planes[:, 2 * c.max_rounds] = (observed < 2).any(1) | (terminal == 5)
        planes[:, 2 * c.max_rounds + 1] = ((observed == 2) | (observed == 3)).any(1) | (terminal == 6)
        planes[:, 2 * c.max_rounds + 2] = terminal == 5
        planes[:, 2 * c.max_rounds + 3] = terminal == 6
        return planes

    def forward(self, tokens, scalar_features=None, *, open_boundary=True):
        if not open_boundary:
            raise ValueError("TimeChannelCNN implements open-window risk only")
        x = self.temporal_projection(self.encode(tokens))
        for block in self.blocks:
            x = block(x)
        hidden = self.hidden_aux(x).squeeze(1)
        data = self.scatter(F.silu(self.scatter_norm(x)))
        context = (data * self.logical_mask[None, None]).sum(dim=(-1, -2))
        if self.config.global_pool:
            context = torch.cat([context, data.mean(dim=(-1, -2))], dim=1)
        if self.config.scalar_dim:
            if scalar_features is None or tuple(scalar_features.shape) != (len(tokens), self.config.scalar_dim):
                raise ValueError("known online context has incorrect shape")
            context = torch.cat([context, scalar_features.to(context.dtype)], dim=1)
        out = dict(risk_logit=self.risk_head(context).squeeze(1), hidden_map_logits=hidden)
        if self.hidden_coords.numel():
            out["hidden_logits"] = hidden[:, self.hidden_coords[:, 0], self.hidden_coords[:, 1]]
        return out

    def configuration(self):
        return asdict(self.config)
