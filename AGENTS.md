# Cascade decoder scope

Use the `cascade_postselection` Conda environment maintained by the sibling simulator.
Run `conda run -n cascade_postselection python -m pytest -q` for package tests.

This package owns static decoder geometry, tokenization, frozen inference, and the released training recipes.
Sampling for experiments, matching gaps, and post-selection analysis belong to the simulator.
The open API accepts only visible detector columns and static detector IDs. Hidden locations receive
upstream token 4 on the native grid. Observable order is native Stim order, and positive logits predict one.

Keep CoDecoder attribution and released checkpoint compatibility. Reuse the existing network and training
sources. The [open-window reproduction](../cascade-postselection-sim/docs/research/open_window_reproduction/00_START_HERE.md)
extends the model and training primitives in a separate namespace. Streaming, new research objectives and cluster sweeps remain outside scope.
