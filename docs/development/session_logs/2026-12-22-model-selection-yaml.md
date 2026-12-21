# Model selection and YAML — 2026-12-22

Added YAML settings and model selection for compact local U-Net++ and the fixed upstream nnU-Net-derived PlainConvUNet. The latter does not run the self-configuring nnU-Net framework. See methodology.md for method details. JSON and CLI settings remain supported; Kaggle uses YAML presets.

On CPU, synthetic validation-only runs through `python -m src.train` used base revision c125c55 with uncommitted changes, seed 42, 32-pixel inputs, batch size 2, one epoch and seven discs. Each had 2 usable training and 2 validation studies, saved and restored a checkpoint and wrote validation predictions. Artifacts: `echonet_results/unet-plus-plus-pilot/` and `echonet_results/nnunet-2d-pilot/`. These are execution checks, not scientific comparisons. The hosted Kaggle environment, real patient data and full runs remain unverified.
