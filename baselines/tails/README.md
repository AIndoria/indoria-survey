# Tails Phase 01 feasibility

Tails is an optional, nonblocking Phase 01 assessment. The frozen source is MIT licensed, but this repository does not redistribute the checkpoint or astronomy inputs.

The pinned source expects TensorFlow 2.5.1, NumPy 1.19.2 and EfficientNet 1.1.1. Its documented preprocessing can invoke SWarp. The frozen test names one known-object ZTF product, but the product bytes were not obtained. The named Google Cloud checkpoint returned HTTP 403 to the bounded anonymous range probe; no checkpoint generation, checksum or separate model terms could be verified.

No runtime was installed and no inference was attempted because the required model/input evidence was unavailable. `uv run python tools/baselines.py prepare --model tails --allow-download --no-build` writes the local ignored feasibility evidence to `data/raw/baselines/tails/feasibility.json`. The committed source and this note are not a Tails reproduction or a scientific evaluation.
