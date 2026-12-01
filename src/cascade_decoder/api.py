"""Frozen Cascade inference on native detector values or visible subsets."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch

from .references import read_bb_reference

ABSENT = 4


@dataclass(frozen=True)
class SurfaceGeometry:
    """Static rotated surface geometry in detector order.

    The grid has rounds+1 time slices. A check type of zero means X.
    Support contains the (row, column) data cells of native observable 0.
    """

    d: int
    R: int
    t: np.ndarray
    typ: np.ndarray
    i: np.ndarray
    j: np.ndarray
    support: np.ndarray

    def __post_init__(self):
        for key in ("t", "typ", "i", "j", "support"):
            array = np.asarray(getattr(self, key))
            if array.dtype.kind not in "iu":
                raise ValueError(f"surface geometry {key} must be an integer array")
            array = array.astype(np.int64, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, key, array)
        for key, bound in (("t", self.R + 1), ("typ", 2), ("i", self.d + 1), ("j", self.d + 1)):
            array = getattr(self, key)
            if not len(self.t) or array.shape != (len(self.t),) or np.any((array < 0) | (array >= bound)):
                raise ValueError(f"surface geometry has invalid {key}")
        if (self.support.ndim != 2 or self.support.shape[1] != 2 or not len(self.support)
                or np.any((self.support < 0) | (self.support >= self.d))):
            raise ValueError("invalid surface observable support")


@dataclass(frozen=True)
class ObservationSpec:
    """Column order for visible-only input. None denotes native closed input."""

    detector_ids: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.detector_ids is not None:
            ids = tuple(self.detector_ids)
            if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in ids):
                raise ValueError("detector IDs must be nonnegative integers")
            if len(set(ids)) != len(ids):
                raise ValueError("visible detector IDs must be unique")
            object.__setattr__(self, "detector_ids", ids)


@dataclass(frozen=True)
class DecoderCapabilities:
    geometry: str
    detector_count: int
    observable_order: tuple[int, ...]
    native_grid: tuple[int, ...]
    input_policies: tuple[str, ...] = ("closed_reproduction", "open_visible_transfer:absent")

    @property
    def observable_count(self):
        return len(self.observable_order)


@dataclass(frozen=True)
class DecodeResult:
    logical_predictions: np.ndarray
    logical_logits: np.ndarray
    scores: dict[str, np.ndarray]


def surface_geometry(distance):
    from ._surface_layout import Layout
    layout = Layout(distance)
    return SurfaceGeometry(layout.d, layout.R, layout.t, layout.typ, layout.i, layout.j, layout.support)


def bb72_geometry(reference):
    from ._bb_layout import Layout
    return Layout("bb72", circuit=read_bb_reference(reference))


class CascadeDecoder:
    """A model and its observation adapter. Each call runs in inference mode."""

    def __init__(self, model, capabilities, device, precision):
        self.model = model.to(device).eval()
        self.capabilities = capabilities
        self.device = torch.device(device)
        self.precision = precision
        nodes = torch.empty(model.D, dtype=torch.long, device=self.device)
        valid = model.gidx < model.D
        nodes[model.gidx[valid]] = torch.where(valid)[0]
        self._nodes = nodes

    def _columns(self, values, observation):
        ids = observation.detector_ids
        expected = self.model.D if ids is None else len(ids)
        if ids and max(ids) >= self.model.D:
            raise ValueError("observation contains a detector outside the native geometry")
        if isinstance(values, np.ndarray) and not values.flags.c_contiguous:
            values = np.ascontiguousarray(values)
        values = torch.as_tensor(values)
        if values.ndim != 2 or values.shape[1] != expected:
            raise ValueError(f"expected detector values with shape [shots, {expected}]")
        if values.is_complex() or not torch.all((values == 0) | (values == 1)).item():
            raise ValueError("detector values must be binary")
        nodes = None if ids is None else self._nodes[torch.tensor(ids, dtype=torch.long, device=self.device)]
        return values, nodes

    def _tokens(self, values, nodes):
        values = values.to(device=self.device, dtype=torch.uint8)
        if nodes is None:
            return self.model.tokens(values)
        tokens = torch.full((len(values), self.model.gidx.numel()),
                            ABSENT, dtype=torch.long, device=self.device)
        tokens[:, nodes] = self.model.tbase[nodes] + values
        return tokens

    @torch.inference_mode()
    def tokens(self, values, observation=ObservationSpec()):
        """Inspect tokens without running inference. Columns follow observation.detector_ids."""
        return self._tokens(*self._columns(values, observation))

    @torch.inference_mode()
    def predict(self, values, observation=ObservationSpec(), batch_size=32):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        values, nodes = self._columns(values, observation)
        self.model.eval()
        logits = np.empty((len(values), self.model.k), dtype=np.float32)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            for start in range(0, len(values), batch_size):
                batch = values[start:start + batch_size]
                tok = self._tokens(batch, nodes)
                logits[start:start + len(batch)] = self.model.readout(self.model.backbone(tok)).float().cpu().numpy()
        magnitude = np.abs(logits)
        scores = {"abs_logit": magnitude, "min_abs_logit": magnitude.min(axis=1)}
        if self.model.k == 1:
            tail = np.exp(-magnitude[:, 0])
            scores["bit_error_probability"] = tail / (1 + tail)
        return DecodeResult((logits > 0).astype(np.uint8), logits, scores)


def build_decoder(config, *, geometry, device="cpu", backend="torch", precision="auto"):
    """Construct the upstream architecture on explicitly supplied static geometry."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"device {device} is unavailable")
    if precision not in ("auto", "fp32", "bf16") or backend not in ("torch", "triton"):
        raise ValueError("select an explicit torch/triton backend and auto/fp32/bf16 precision")
    if precision == "auto":
        precision = "bf16" if device.type == "cuda" else "fp32"
    config = dict(config)
    if config.get("arch", "cascade") not in ("cascade", "cascade_bb", "cascade_surface"):
        raise ValueError("checkpoint/config does not specify Cascade architecture")
    for axis in ("H", "L"):
        if type(config.get(axis)) is not int or config[axis] < 1:
            raise ValueError(f"model {axis} must be a positive integer")
    if isinstance(geometry, SurfaceGeometry):
        if backend != "torch" or "code" in config:
            raise ValueError("surface Cascade requires a surface configuration and the torch backend")
        from . import _surface_net
        for key in ("d", "R"):
            value = getattr(geometry, key)
            if config.setdefault(key, value) != value:
                raise ValueError(f"checkpoint/config {key} does not match surface geometry")
        model = _surface_net.build(config, geometry)
        family, grid = "surface", (model.T, model.G, model.G)
    else:
        from . import _bb_layout, _bb_net
        if not isinstance(geometry, _bb_layout.Layout) or geometry.code != "bb72":
            raise ValueError("expected surface geometry or the native BB72 geometry")
        if config.setdefault("code", geometry.code) != geometry.code or "d" in config:
            raise ValueError("checkpoint/config does not match BB72 geometry")
        if backend == "triton":
            if device.type != "cuda":
                raise ValueError("the Triton backend requires a CUDA device")
            try:
                _bb_net.triton_operator()
            except ImportError as error:
                raise ValueError("the Triton backend requires the CUDA Triton package") from error
        config["conv_impl"] = backend
        model = _bb_net.build(config, geometry)
        family, grid = "bb72", (2, model.geo.T, model.geo.l, model.geo.m)
    capabilities = DecoderCapabilities(family, model.D, tuple(range(model.k)), grid)
    return CascadeDecoder(model, capabilities, device, precision)


def load_decoder(checkpoint, *, geometry, device="cpu", backend="torch", precision="auto", weights="ema"):
    """Load a released Cascade checkpoint or an upstream-recipe training output strictly."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "cfg" not in saved or weights not in saved:
        raise ValueError(f"{checkpoint} must contain Cascade cfg and {weights} weights")
    decoder = build_decoder(saved["cfg"], geometry=geometry, device=device, backend=backend, precision=precision)
    decoder.model.load_state_dict(saved[weights], strict=True)
    return decoder
