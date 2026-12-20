# Kaggle U-Net results review — 2026-12-20

- Reviewed the executed notebook under `echonet_results/kaggle/20-12-2026 unet/` and recorded its full held-out test results, settings, usable counts, and provenance in [results](../../results.md#kaggle-u-net-held-out-test--2026-12-20). The separate smoke run is validation-only.
- The notebook reports a completed 50-epoch run, a restored epoch-25 checkpoint, and test artifacts. Only the notebook is present locally; the listed checkpoint, predictions, provenance, and logs could not be independently checked. The local intake is Git-ignored. Retain the full output directory for verification.
- The full-run preview cell requests `five_validation_segmentation_examples.png`, while the listed full output is `five_test_segmentation_examples.png`; that particular preview was skipped. This does not establish that the test artifact is locally available.
- Checked reported metrics and counts against the notebook's saved full-run output. No training or new evaluation was run in this review.
