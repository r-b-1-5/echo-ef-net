# Package refactor — 2026-12-19

- Split data source handling, preparation and loaders into `src/data/`;
  prediction, plots and reporting into `src/evaluation/`; the local U-Net and
  its loader into `src/models/`; and the training engine and objectives into
  `src/training/`. Kept the shared `python -m src.train` entry point and
  compatibility exports for previous module imports. The old `src.models`
  class names remain resolvable for legacy pickles. No model selection or
  intentional scientific-method change was introduced.
- Considered the separate datasets and utilities in [EchoNet-Dynamic](https://github.com/echonet/dynamic/tree/e01d02947b20604b0ba1a427f3cf6f4890dc4e9c/echonet),
  the data, networks and engines packages in [MONAI](https://github.com/Project-MONAI/MONAI/tree/b4dce70e165dc33e060ce2cda02e16c9c87b2249/monai),
  and the domain packages in the local omicsGAN and GigaTIME references. The
  resulting layout is scaled to this smaller project.
- Verification: CLI help for training and Kaggle wrapper; compatibility and
  fallback model tests; synthetic end-to-end test through the shared entry
  point with a tiny substituted model. The synthetic fixture checks split
  counts, checkpoint, predictions, summary, and valid hard-mask count; its
  temporary artifacts are deleted after the test. No real EchoNet-Dynamic or
  hosted Kaggle run was performed. The synthetic model is not the U-Net and
  its results are not scientific performance estimates.
