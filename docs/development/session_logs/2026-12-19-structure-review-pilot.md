# Structure review and synthetic pilot — 2026-12-19

- The data, models, training and evaluation packages are suitable places to add
  code and tests. The current pipeline still selects U-Net directly; adding a
  second model requires selection through configuration, an explicit input/output
  contract or adapters, and architecture-aware artifact names and provenance.
  Checkpoints currently omit architecture and model-source metadata. The
  upstream U-Net clone is unpinned and broad import failures trigger fallback.
- Existing correctness issue: `simpson_discs` accepts values 1–7, but the hard
  mask estimator requires at least eight valid bins, so all such estimates are
  invalid. Some diagnostic text also always says 20 discs. This was not changed
  during the review. Existing tests are a starting point; add selection,
  numerical parity, ED/ES and model-specific tests as features are integrated.
- Pilot: six generated 32 × 32 videos, not patient data; two each for train,
  validation and test. Base revision `ca860cc4cf6cdbc712ee24c17ce91f2422f4cb60`
  with uncommitted refactor and prior local changes. Invoked `python -m src.train`
  with seed 42, batch size 2, one epoch, 10 discs and AMP disabled on CPU. An
  empty `Pytorch-UNet` directory caused the loader to use the local fallback;
  the upstream model was not tested. This is a pipeline check, not a benchmark.
- Completed with usable counts 2/2/2, checkpoint creation and restoration,
  predictions and summary; valid hard-mask EF count 2/2. Pilot files, including
  the command log, synthetic data and outputs, are under the ignored directory
  `echonet_results/structure-review-pilot/`. `python -m unittest discover -s tests -v`
  passed all three tests. No real-data or hosted Kaggle validation was run.
