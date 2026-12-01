# Cascade decoder

Python package for the Surface CS13 and BB72 C14/C6 Cascade networks. This is a fork of
[CoDecoder's third-party reimplementation](https://github.com/a85tract/CoDecoder), based on
`542c45dd675e7c17197424398b24913179ced71f`. The original architecture is described in
[Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation](https://arxiv.org/abs/2604.08358).
The [upstream README](UPSTREAM_README.md), [license](LICENSE), and [notice](NOTICE) are retained.

Clone this repository next to [cascade-postselection-sim](https://github.com/AKTKN/cascade-postselection-sim).
Run the simulator's bootstrap script for the dedicated CPU or CUDA Conda environment.

```bash
bash ../cascade-postselection-sim/scripts/bootstrap.sh cpu
conda run -n cascade_postselection python -m pytest -q
```

Run the closed inference example from this checkout.

```python
import numpy as np
from cascade_decoder import load_decoder, surface_geometry

decoder = load_decoder("weights/cascade_d13/CS13/final_ema.pt", geometry=surface_geometry(13))
result = decoder.predict(np.zeros((1, decoder.capabilities.detector_count), dtype=bool))
print(result.logical_predictions, result.logical_logits, result.scores["min_abs_logit"])
```

See the [architecture and API](docs/architecture.md) for visible-only inference,
checkpoint formats, and the original Cascade training entries.
