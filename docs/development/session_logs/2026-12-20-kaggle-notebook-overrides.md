# Kaggle notebook overrides — 2026-12-20

- Added editable smoke and full dictionaries to the training notebook. They
  overlay the selected JSON presets, print resolved settings, and write configs
  outside the clean checkout; the wrapper records settings and maintains its
  smoke/full split policy. Added the image-size setting to the trace notebook.
  See the [README](../../../README.md) for usage.
- Verified the generated smoke config through `python -m src.train` using the
  generated synthetic videos in `echonet_results/structure-review-pilot/data`,
  project base revision `1e76b212d0706377633d8d52332cb90e90d92ba6` with
  uncommitted changes, CPU PyTorch 2.15.0, local U-Net, seed 42, image size 32,
  batch size 2, one epoch, seven discs, AMP and plots disabled. Usable train/val
  counts were 2/2. The checkpoint and validation predictions are under
  `echonet_results/notebook-overrides-pilot`; the generated config is
  `echonet_results/notebook-settings-check-smoke_config.json`.
- Synthetic validation global Dice/IoU were 0.4402/0.2822; per-frame Dice/IoU
  were 0.4336 ± 0.1014/0.2822 ± 0.0830, with hard-mask EF valid for 2/2. These
  are engineering checks, not patient-data performance estimates. Test studies
  were not evaluated. All 17 unit tests passed and notebook cells compile;
  hosted Kaggle, attached real data,
  and CUDA remain unverified. Commit and push changes before selecting their
  revision in Kaggle.
