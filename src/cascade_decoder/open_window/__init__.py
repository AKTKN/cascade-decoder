"""Checkpoint-compatible finite-window confidence models from the d=11 experiment."""

import numpy as np
import torch

try:
    from numpy._core.multiarray import scalar
except ImportError:  # NumPy 1.x
    from numpy.core.multiarray import scalar

from .hybrid_model import HybridConfig, VirtualResidualCNN
from .joint_hybrid_model import JointVirtualResidualCNN
from .model_large import TimeChannelCNN, TimeChannelConfig


def load_checkpoint(path):
    """Load a finite-window checkpoint, its metadata, and the model in evaluation mode."""
    scalar_types = [(scalar, "numpy._core.multiarray.scalar"), (scalar, "numpy.core.multiarray.scalar"),
                    np.dtype, *[type(np.dtype(t)) for t in (np.float32, np.float64, np.int32, np.int64)]]
    with torch.serialization.safe_globals(scalar_types):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    architecture = checkpoint.get("architecture")
    if architecture == "virtual_residual":
        model = VirtualResidualCNN(HybridConfig(**config), hidden_coords=checkpoint["hidden_coords"])
    elif architecture == "joint_virtual_residual":
        model = JointVirtualResidualCNN(HybridConfig(**config), hidden_coords=checkpoint["hidden_coords"])
    elif architecture == "temporal_channels":
        model = TimeChannelCNN(TimeChannelConfig(**config), hidden_coords=checkpoint.get("hidden_coords") or None)
    else:
        raise ValueError(f"unknown open-window checkpoint architecture {architecture!r}")
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint
