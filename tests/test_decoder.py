import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest
import torch

from cascade_decoder import (
    ObservationSpec, bb72_geometry, build_decoder, load_decoder, reference_bb72, reference_surface, surface_geometry,
)
from cascade_decoder.references import UPSTREAM_REVISION


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)


@pytest.fixture
def relay_reference():
    path = Path(os.environ.get(
        "CASCADE_BB_REFERENCE", ROOT.parent / "cascade-postselection-sim/resources/bb72_relay_p003.stim"
    ))
    if not path.is_file():
        pytest.skip("prepare the pinned Relay BB72 circuit")
    return path


def _original(monkeypatch, source_path):
    code = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{UPSTREAM_REVISION}:{source_path}"])
    qnd = ROOT / "training/bb/qldpc_neural"
    bb = ROOT / "training/bb/ising_compare"
    for path in (qnd, bb):
        monkeypatch.syspath_prepend(str(path))
    module = ModuleType("upstream_cascade_reference")
    exec(compile(code, source_path, "exec"), module.__dict__)
    return module


def _match_reference(monkeypatch, reference, path, layout, circuit):
    decoder = load_decoder(path, geometry=layout, precision="fp32")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = _original(monkeypatch, reference).build(checkpoint["cfg"], layout).eval()
    model.load_state_dict(checkpoint["ema"], strict=True)
    det, _ = circuit.compile_detector_sampler(seed=927).sample(3, separate_observables=True)
    with torch.inference_mode():
        expected = model(torch.from_numpy(det)).numpy()
    result = decoder.predict(det, batch_size=3)
    np.testing.assert_array_equal(result.logical_logits, expected)
    np.testing.assert_array_equal(result.logical_predictions, expected > 0)
    np.testing.assert_array_equal(result.scores["abs_logit"], np.abs(expected))
    np.testing.assert_array_equal(result.scores["min_abs_logit"], np.abs(expected).min(axis=1))
    assert decoder.capabilities.observable_order == tuple(range(circuit.num_observables))


def test_released_cs13_matches_unmodified_upstream(monkeypatch):
    _match_reference(monkeypatch, "cascade/d13/surface/surface_net.py",
                     ROOT / "weights/cascade_d13/CS13/final_ema.pt", surface_geometry(13), reference_surface(13, 0.006))


@pytest.mark.parametrize("variant,noise", [("C6", "uniform"), ("C14", "uniform"), ("C6p", "depspam_fm"), ("C14p", "depspam_fm")])
def test_released_bb_matches_unmodified_upstream(monkeypatch, relay_reference, variant, noise):
    _match_reference(monkeypatch, "training/bb/ising_compare/bb/cascade_net.py",
                     ROOT / f"weights/cascade_bb72/{variant}.pt", bb72_geometry(relay_reference),
                     reference_bb72(relay_reference, 0.0055, noise))


def test_visible_token_isolation_and_frozen_buffers():
    geom = surface_geometry(7)
    torch.manual_seed(31)
    decoder = build_decoder({"H": 8, "L": 2}, geometry=geom)
    # Randomize the zero-initialized final layer so the invariance assertion exercises the backbone.
    with torch.no_grad():
        decoder.model.mlp2.weight.normal_()
    before = {name: x.clone() for name, x in
              list(decoder.model.named_parameters()) + list(decoder.model.named_buffers())}
    det, _ = reference_surface(7, 0.009).compile_detector_sampler(seed=29).sample(5, separate_observables=True)
    ids = np.flatnonzero(geom.t < geom.R - 1)
    observation = ObservationSpec(tuple(ids))
    changed = det.copy()
    changed[:, geom.t >= geom.R - 1] ^= True
    tokens = decoder.tokens(det[:, ids], observation)
    torch.testing.assert_close(tokens, decoder.tokens(changed[:, ids], observation), rtol=0, atol=0)
    available = torch.isin(decoder.model.gidx, torch.tensor(ids))
    assert torch.all(tokens[:, ~available] == 4)
    torch.testing.assert_close(tokens[:, available], decoder.tokens(det)[:, available])
    decoder.predict(det, batch_size=2)
    a = decoder.predict(det[:, ids], observation, batch_size=2)
    b = decoder.predict(torch.from_numpy(changed[:, ids]), observation, batch_size=2)
    assert np.ptp(a.logical_logits) > 0
    np.testing.assert_array_equal(a.logical_logits, b.logical_logits)
    np.testing.assert_array_equal(a.logical_predictions, b.logical_predictions)
    for key in a.scores:
        np.testing.assert_array_equal(a.scores[key], b.scores[key])
    np.testing.assert_allclose(a.scores["bit_error_probability"], 1 / (1 + np.exp(a.scores["abs_logit"][:, 0])))
    for name, x in list(decoder.model.named_parameters()) + list(decoder.model.named_buffers()):
        torch.testing.assert_close(x, before[name], rtol=0, atol=0)
    assert not decoder.model.training
    with pytest.raises(ValueError, match="shape"):
        decoder.predict(det, observation)
    with pytest.raises(ValueError, match="duplicate|unique"):
        ObservationSpec((1, 1))
    with pytest.raises(ValueError, match="binary"):
        decoder.predict(np.full((1, len(ids)), 2), observation)
    full = ObservationSpec(tuple(range(len(geom.t))))
    torch.testing.assert_close(decoder.tokens(det), decoder.tokens(det, full))
    assert torch.all(decoder.tokens(det[:, :0], ObservationSpec(())) == 4)


@pytest.mark.parametrize("family", ["surface", "bb"])
def test_packaged_cascade_training_smoke(tmp_path, request, family):
    output = tmp_path / family
    common = ["--run", "smoke", "--run-id", "937", "--output", str(output), "--H", "4", "--L", "1",
              "--batch", "2", "--steps", "1", "--workers", "1", "--monitor-shots", "0", "--log-every", "1"]
    if family == "surface":
        cmd = ["cascade-train-surface", "--d", "7"]
        geom = surface_geometry(7)
    else:
        reference = request.getfixturevalue("relay_reference")
        cmd = ["cascade-train-bb", "--reference", str(reference), "--conv-impl", "torch"]
        geom = bb72_geometry(reference)
    result = subprocess.run([*cmd, *common], cwd=tmp_path, text=True, capture_output=True, timeout=90,
                            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 1
    assert torch.count_nonzero(checkpoint["model"]["mlp2.weight"])
    decoder = load_decoder(output / "final_ema.pt", geometry=geom)
    assert np.isfinite(decoder.predict(np.zeros((1, decoder.capabilities.detector_count), bool)).logical_logits).all()
