# Cascade decoder architecture

The public API in `cascade_decoder.api` wraps CoDecoder's Cascade networks. The source
links in `src/cascade_decoder` point to the original training modules in this fork, so
editable and wheel installs use the same implementation. The wheel includes the legacy
surface circuits and checked grids. Checkpoints are external to the wheel. BB72 uses the
pinned Relay reference circuit supplied by the caller.

| Component | Responsibility |
| --- | --- |
| `surface_geometry(distance)` | Native surface detector grid and logical support |
| `bb72_geometry(reference)` | BB72 torus, detector types, and twelve native logical supports |
| `reference_surface(distance, p)`, `reference_bb72(reference, p, noise)` | Reference circuit construction using upstream noise transforms |
| `build_decoder(config, geometry=...)` | Construct the same architecture for bounded tests or original-recipe training |
| `load_decoder(checkpoint, geometry=...)` | Strictly load a Cascade configuration and EMA tensors |
| `decoder.predict(values, observation=..., batch_size=...)` | Evaluate a batch, returning hard and soft output |
| `decoder.capabilities` | Detector count, grid, observable order and input policies |

A checkpoint contains the model's `cfg` and `ema` state. Pass `weights="model"` for the raw
weights in a trainer's `last.pt`. The loader preserves the checkpoint's width, depth, residual
convention and residual dtype flag. CPU defaults to Torch FP32. CUDA defaults to BF16 autocast,
and BB72 supports explicit `backend="triton"` with the CUDA dependencies. FP32 can be selected
explicitly. Outputs are NumPy arrays in native Stim observable order, logits are float32, and
a strictly positive logit predicts one. `abs_logit` is per observable, `min_abs_logit`
ranks blocks, and `bit_error_probability` is available for one-observable models.

```python
from cascade_decoder import ObservationSpec

# Columns in visible_values are ordered exactly as visible_ids.
result = decoder.predict(visible_values, ObservationSpec(tuple(visible_ids)), batch_size=16)
```

The observation adapter constructs the native token tensor with token 4 at every hidden
location. Visible positions use `2 * check_type + bit`. The backbone, readout, parameters,
and BatchNorm buffers are shared across views and run in evaluation mode. The simulator
owns measurement availability and must supply only visible values here.

## Training

`cascade-train-surface` and `cascade-train-bb` expose the reimplementation's original
BCE, Muon/Lion, noise curriculum, EMA and monitor logic. Pass an explicit `--output`
directory, and for BB72 pass `--reference` to the pinned Relay circuit. Add `--resume`
to read the existing `last.pt` in that output directory. The simulator includes single-GPU
CS13 and C14 argument files. The packaged path supports BB72 and the six surface distances
with upstream resources (7, 9, 11, 13, 15, and 17).
