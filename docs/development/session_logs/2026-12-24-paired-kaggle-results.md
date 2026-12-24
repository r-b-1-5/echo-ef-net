# Paired Kaggle results — 2026-12-24

Imported the four paired-frame full-run results from the Git-ignored `echonet_results/kaggle_paired_frames_run_24-12/` intake. The [results record](../../results.md#kaggle-paired-frame-held-out-tests--2026-12-24) contains the revision, dataset, settings, model sources, metrics and artifact locations. Updated the README to point to the new held-out results; no methods or code changed.

Checked saved full-run provenance, summaries and logs, and confirmed all four prediction CSVs have 1,276 unique test IDs with identical study sets. Recomputed hard EF valid counts and MAE from the CSVs; these agree with the summaries. U-Net++ has 1,275 valid hard EF estimates; the other models have 1,276. Logs report completed 50-epoch runs and test artifacts. The saved artifacts were inspected without rerunning training or independently reproducing segmentation metrics.

These are single-seed results on one dataset split. They do not establish external generalization or uncertainty in model differences. The revision predates the current volume-order diagnostic; no new real-data video workflow validation was performed.
