# Trace, diagnostics, and validation-only pilot — 2026-12-20

- Implemented the shared one-study preprocessing trace, configurable progress
  and plots, per-split exclusion counts, and Kaggle training and trace wrappers.
  The bounded Kaggle default now selects and evaluates train/validation only;
  its checkpoint-selection and diagnostic metrics use the same validation set.
  Test evaluation remains an explicit full-run option. Shared source CSVs are
  read to identify official splits; test videos are not opened in the pilot.
  See [methodology](../../../methodology.md) and [README](../../../README.md).
- Verification used the six generated 32 × 32 videos under ignored
  `echonet_results/structure-review-pilot/data`, not patient data. Base revision
  `57c52bcea4dc9bc1eceab12c4910f7aa253b7fa8`, with uncommitted changes; CPU,
  PyTorch 2.15.0+cpu, seed 42, local U-Net, one epoch, batch size 2, seven discs,
  AMP disabled. Local `tqdm` was supplied via `PYTHONPATH`; it is now listed in
  requirements. Both runs restored the best epoch-one checkpoint.
- The full synthetic engineering check used `python -m src.train --data-root
  echonet_results/structure-review-pilot/data --output-dir
  echonet_results/trace-diagnostics-full --architecture local_unet --image-size
  32 --epochs 1 --batch-size 2 --simpson-discs 7 --disable-amp --progress off
  --plots off`. Usable train/validation/test counts were 2/2/2; checkpoints,
  summary, and test predictions were saved without figures. Synthetic test
  global Dice/IoU were 0.4402/0.2822, per-frame Dice 0.4336 ± 0.1014 and IoU
  0.2822 ± 0.0830, with hard-mask EF valid for 2/2. These are execution checks,
  not performance estimates.
- The validation-only synthetic check used the same settings with
  `--validation-only --max-plot-examples 1` and output directory
  `echonet_results/trace-diagnostics-validation`. Usable train/validation counts
  were 2/2, and validation predictions and figures were saved. A separate
  regression puts a test row first and checks no test video is opened or
  test-named artifact written. The one-study trace of synthetic `val_a` matched
  its saved validation row (ED frame 0, ES frame 1, areas 374 and 204 pixels);
  artifacts are in `echonet_results/trace-diagnostics-one-study`.
- Both notebooks parse and their Python cells compile. The Kaggle wrapper test
  mocks process and Git calls; it checks the bounded command forces validation
  only and the full command requires explicit selection. Fourteen discovered
  unit tests and the separately added wrapper test passed. The hosted Kaggle
  runtime, attached dataset version/layout, CUDA, real-data runs and actual
  upstream U-Net have not been verified. Commit and push these changes before
  selecting their revision in Kaggle; the wrappers require a clean checkout.
