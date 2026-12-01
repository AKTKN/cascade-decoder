# Status

Public fork of CoDecoder at baseline `542c45dd675e7c17197424398b24913179ced71f`.
The package exposes released CS13 and BB72 Cascade models, hard and soft inference, the
native absent-token transfer path, and both original training entry points. The simulator
owns the `cascade_postselection` environment. Relay is a read-only pinned reference.

## Verified locally

- `conda run --no-capture-output -n cascade_postselection python -m pytest -q` passed
  8 tests on Python 3.12.16 and PyTorch 2.11.0+cpu.
- CS13 and BB72 C14, C14p, C6 and C6p loaded strictly. FP32 logits and predictions matched
  the pinned upstream source exactly on three identical native shots per checkpoint.
- Perturbing all hidden detectors left open tokens, logits, predictions and confidence
  unchanged. Parameters and BatchNorm buffers were unchanged after both views.
- The packaged surface and BB72 trainers each completed a one-step CPU smoke test.
- Both packages were built and installed as wheels in the same environment. An independent
  program outside both checkouts loaded CS13 and C6 and executed both views. Editable installs
  were restored.

CUDA/BF16 and Triton execution still require a compatible GPU. Full checkpoint retraining and
paper-scale statistics remain future runs. The next experiment is to compare the frozen
checkpoint views at a prespecified shot budget and physical-noise point.
