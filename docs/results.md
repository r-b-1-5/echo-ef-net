# Results

## Method 1 — Segmentation-based EF

### Historical U-Net test results

These metrics were transcribed from an earlier `revised-unet.ipynb` run. It reported 7,460 usable training studies, 1,288 validation studies, and 1,276 test studies. The notebook and run artifacts are unavailable in this checkout, and the valid hard-mask EF count is unknown.

| Metric | Recorded result |
|---|---:|
| Test global foreground Dice | `0.9305` |
| Test global foreground IoU | `0.8700` |
| Mean per-frame Dice | `0.9253 ± 0.0396` |
| Mean per-frame IoU | `0.8632 ± 0.0634` |
| Soft-mask Simpson EF MAE | `4.55` percentage points |
| Hard-mask Simpson EF MAE | `4.54` percentage points |
| Hard-mask Simpson EF RMSE | `6.31` percentage points |
| Threshold-task accuracy (`EF < 50%`) | `0.8942` |
| Threshold-task F1 score (`EF < 50%`) | `0.7627` |
| Threshold-task ROC-AUC | `0.9449` |

### Kaggle U-Net held-out test — 2026-12-20

The executed [Kaggle notebook](../echonet_results/kaggle/20-12-2026%20unet/echo-ef-net-kaggle-training.ipynb) reports a full run on `mahnurrahman/echonet-dynamic` version 1, using project commit `82ad39598c4a640c84ca62de846d99fbcf1d2fc6` and the local U-Net (`src/models/unet.py`, SHA-256 `a196638b5d83d754d3d19a82ca54744cc89f06d4ab4f3fc6cb5ecf92615cb830`). The checkout was reported clean. It used seed 42, 112 × 112 inputs, batch size 8, AdamW with initial learning rate 0.0001 and weight decay 0.00001, 50 epochs, 20 Simpson discs, and CUDA with AMP on a Tesla T4. The best combined validation loss was 0.165907 at epoch 25; that checkpoint was restored for testing.

The official train, validation, and test splits yielded 7,460/7,465, 1,288/1,288, and 1,276/1,277 usable studies respectively. The test results cover 1,276 paired studies (2,552 ED/ES frames). Frame count follows from the paired outputs shown in the notebook.

| Test segmentation | Global foreground Dice | Global foreground IoU | Per-frame Dice, mean ± SD | Per-frame IoU, mean ± SD |
|---|---:|---:|---:|---:|
| Local U-Net | 0.931145 | 0.871162 | 0.926002 ± 0.037308 | 0.864292 ± 0.060454 |

| Test EF against released clinical labels | Result |
|---|---:|
| Soft-mask Simpson MAE | 4.4221 percentage points |
| Hard-mask Simpson MAE | 4.5149 percentage points |
| Hard-mask Simpson RMSE | 6.29 percentage points |
| Hard-mask EF R² | 0.735 |
| Valid hard-mask EF | 1,276/1,276 studies |

For the experimental `EF < 50%` task, the notebook reports accuracy 0.8942, precision 0.8233, recall 0.6702, F1 0.7389, and ROC-AUC 0.9436 on 1,276 studies. EF is a single-view approximation; volumes are relative pixel³, without physical spacing. See [methodology](../methodology.md) for interpretation and limitations.

The notebook also records a separate one-epoch, bounded train/validation smoke run; its validation metrics are development diagnostics and are not included above. The notebook lists a checkpoint, provenance, run log, summary, and predictions under `/kaggle/working/echo_ef_full_01/`, but only the executed notebook is present in the local intake directory. Metrics and coverage therefore come from its saved output and cannot yet be checked against the separate files. The intake directory is Git-ignored. The historical results above lack their original artifacts, so matching cohort membership or direct parity cannot be established.

### Kaggle paired-frame held-out tests — 2026-12-24

Four full runs used EchoNet-Dynamic `mahnurrahman/echonet-dynamic` version 1 and project revision `e9fe820dff0a2037ba85e7555e87c0373845a64c`. The saved provenance records seed 42, 112 × 112 images, batch size 8, 50 epochs, AdamW with learning rate 0.0001 and weight decay 0.00001, EF loss weight 1, and 20 Simpson discs. Logs report a Tesla T4, CUDA and AMP. Each run restored its best combined-validation-loss checkpoint before test evaluation. The recorded usable train/validation/test counts were 7,460/1,288/1,276 studies; the test set comprises 2,552 paired frames.

| Model | Global Dice | Global IoU | Per-frame Dice, mean ± SD | Per-frame IoU, mean ± SD |
|---|---:|---:|---:|---:|
| Local U-Net | 0.930874 | 0.870686 | 0.925806 ± 0.037825 | 0.864002 ± 0.061057 |
| U-Net++ | 0.928704 | 0.866898 | 0.922787 ± 0.045350 | 0.859404 ± 0.066955 |
| nnU-Net-derived 2D | 0.925852 | 0.861940 | 0.920569 ± 0.042823 | 0.855478 ± 0.067149 |
| DeepLabV3+ | 0.922948 | 0.856920 | 0.917375 ± 0.042168 | 0.849959 ± 0.066924 |

| Model | Soft EF MAE (pp) | Hard EF MAE (pp) | Hard EF RMSE (pp) | Valid hard EF |
|---|---:|---:|---:|---:|
| Local U-Net | 4.4924 | 4.5895 | 6.34 | 1,276/1,276 |
| U-Net++ | 4.5918 | 4.7234 | 6.47 | 1,275/1,276 |
| nnU-Net-derived 2D | 4.7200 | 4.9152 | 6.67 | 1,276/1,276 |
| DeepLabV3+ | 4.9213 | 4.8926 | 6.75 | 1,276/1,276 |

The four prediction tables contain the same 1,276 unique test study IDs; hard EF MAE was checked against the saved predictions. U-Net++ has one unavailable hard EF estimate, so its hard EF metrics use a different denominator. These are single-seed results on one held-out split, without uncertainty estimates or external validation. EF is compared with released clinical labels; the single-view estimate and relative pixel³ volumes have the limitations described in [methodology](../methodology.md#limitations-and-interpretation). The nnU-Net-derived model is a fixed `dynamic-network-architectures` 0.3.1 `PlainConvUNet`, not the full self-configuring framework.

Local model sources and SHA-256 hashes are recorded in each run summary. The Git-ignored intake directory [`echonet_results/kaggle_paired_frames_run_24-12/`](../echonet_results/kaggle_paired_frames_run_24-12/) contains each executed notebook and `<model>/echo_ef_full_01/` with provenance, log, predictions, checkpoint and plots. Separate smoke runs are validation-only and are excluded from the tables. These runs predate the current volume-order diagnostic; their summaries do not report it. No models were rerun for this documentation update.

For new runs, use one row per model and run in the segmentation table. Include global foreground Dice and IoU, per-frame mean ± SD Dice and IoU, and evaluated study and frame counts. Report soft-mask and hard-mask EF errors with explicit labels and give the valid hard-mask count and denominator. Keep validation-only smoke metrics out of held-out test comparisons.

## Method 2 — Spatiotemporal EF

The CNN with LSTM or BiLSTM workflow is at the design stage. If it predicts EF directly, its result table will report study-level EF errors and coverage. Segmentation metrics apply to workflows that produce LV masks.

## Comparing EF across methods

Once both methods have held-out runs, use a common eligible test cohort and the same released EF labels. Report each run's prediction coverage on that cohort. Compare study-level EF MAE and RMSE in percentage points on studies with valid estimates from both methods, and give the matched count and the EF output used for each method. Report threshold-task results separately under the same cutoff.

## Import a Kaggle run

Save the executed notebook with cell outputs and the matching Kaggle output directory under `echonet_results/kaggle/<run-date>-unet/` in the repository, or attach the notebook and available run files in chat. `echonet_results/` is Git-ignored.

- Include `run_summary.txt`, `full_provenance.json` (held-out test) or `smoke_provenance.json` (validation only), and the matching `*_run.log` when available. For older notebooks, include the saved settings or notebook cells that show the dataset version, code revision, model source, seed, and evaluated split. A link to the saved Kaggle version helps identify the source.
- Keep the matching predictions CSV locally for checking study IDs, usable split counts, and the hard-mask EF denominator. Keep checkpoints and other large run artifacts with the original run or in the ignored directory.
- Review the split, settings, model source, usable counts, and artifact paths before adding the result. Mark any missing provenance explicitly. Treat a validation-only smoke run as a development diagnostic.
