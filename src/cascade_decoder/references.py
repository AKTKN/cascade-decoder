"""Static resources for the CoDecoder Cascade reimplementation."""

import hashlib
from pathlib import Path

import stim

UPSTREAM_REVISION = "542c45dd675e7c17197424398b24913179ced71f"
RELAY_REVISION = "d185194ba0cb4101ced4340d82b2ee6d42f225f0"
RELAY_BB72_FILE = (
    "circuit=bicycle_bivariate_72_12_6_memory_X,distance=6,rounds=6,"
    "error_rate=0.003,noise_model=uniform_circuit,basis=CX,A=x^3+y+y^2,B=y^3+x+x^2.stim"
)
RELAY_BB72_SHA256 = "ac17ceaed7d025a702c817de2200a9a65b2726ef733714d78c610b17df23a020"


def read_bb_reference(path):
    if path is None:
        raise ValueError("a path to the pinned Relay BB72 X-memory circuit is required")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != RELAY_BB72_SHA256:
        raise ValueError(f"{path} does not match the pinned Relay BB72 circuit")
    return stim.Circuit(data.decode())


def reference_bb72(path, p, noise="uniform"):
    """Build the native BB72 physical circuit at p from the checked Relay reference."""
    from . import _bb_data, _bb_noise
    if noise not in _bb_data.FAMILIES:
        raise ValueError(f"unsupported BB72 noise profile {noise!r}")
    circuit = _bb_data._rewrite(read_bb_reference(path), _bb_data.BASE_P, float(p))
    return circuit if noise == "uniform" else _bb_noise.build(noise, float(p), src=circuit)


def reference_surface(distance, p):
    """Build the legacy X-memory circuit with its ideal terminal syndrome and readout."""
    from . import _surface_layout
    return _surface_layout.circuit_at(distance, p).copy()
