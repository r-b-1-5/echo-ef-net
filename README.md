# EchoNet-Dynamic: Left Ventricular Segmentation and Ejection Fraction Estimation

A project to estimate left-ventricular ejection fraction (EF) from **EchoNet-Dynamic** echocardiograms using two methods.

1. **Segmentation-based EF.** Segment paired end-diastolic (ED) and end-systolic (ES) frames and estimate EF with a single-view Simpson approximation. U-Net, U-Net++, DeepLabV3+, and an nnU-Net-derived network are available.
2. **Spatiotemporal EF.** Explore convolutional spatial features with an LSTM or bidirectional LSTM (BiLSTM) for temporal analysis. The model and input design are open.

> **Research use only.** This implementation is an experimental reproduction of a notebook workflow. It is not a clinically validated tool and must not be used for diagnosis or treatment decisions.

See [methodology.md](methodology.md) for the methods and limitations. The run commands below exercise the implemented segmentation workflow.

## Dataset

Use the [EchoNet-Dynamic dataset on Kaggle](https://www.kaggle.com/datasets/mahnurrahman/echonet-dynamic) as a local download or an attached Kaggle input. The loader expects this layout:

```text
<DATA_ROOT>/
├── FileList.csv
├── VolumeTracings.csv
└── Videos/
    ├── <study-id>.avi  # .mp4 is also supported
    ├── ...
```

The CSV files must be alongside `Videos/`. Video extensions are case-insensitive; duplicate study IDs are rejected. The Kaggle mirror's layout has not been verified in an attached session.

Required CSV information (column matching is case-insensitive; aliases are in `src/data/preparation.py`):

| File | Required information |
|---|---|
| `FileList.csv` | Study/video filename and official split (`train`, `val`/`validation`, or `test`) |
| `FileList.csv` | EF, or both EDV and ESV so EF can be derived |
| `VolumeTracings.csv` | Study/video filename, frame index, and tracing coordinates `X1`, `Y1`, `X2`, `Y2` |

### Dataset discovery

If `--data-root` is omitted, the loader searches these locations recursively:

1. `/kaggle/input`
2. `/content`
3. The current working directory

Pass `--data-root` explicitly when multiple copies exist. It may be a parent directory; the loader searches below it for both CSV files.

Official splits are preserved. `--train-limit`, `--val-limit`, and `--test-limit` sample rows within each split using the configured seed, before preprocessing excludes unusable records. Usable counts may therefore be lower than the limits.

## Installation

### Requirements

- Python **3.10 or newer**
- PyTorch **2.0 or newer**
- NumPy, pandas, OpenCV, Matplotlib, and scikit-learn (installed through `requirements.txt`)
- Git for the optional Milesial U-Net checkout

### Create an environment

Clone your repository, then enter its directory:

```bash
git clone https://github.com/r-b-1-5/echo-ef-net.git
cd echo-ef-net
```

Create and activate a virtual environment.

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a local NVIDIA GPU, install a PyTorch build compatible with your CUDA setup by using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the remaining project requirements. The project enables automatic mixed precision only when CUDA is available.

The default is the local U-Net. Select `--architecture milesial_unet --model-repo /path/to/clean/Pytorch-UNet` to use an existing clean upstream Git checkout. The checkpoint records the selected source and revision; see [model details](methodology.md#network-input-and-output).

## Run with Python

Ensure the EchoNet-Dynamic dataset is in the expected layout, then run:

```bash
python -m src.train --config configs/full.yaml
```

This starts preprocessing, model construction, training, best-checkpoint restoration, held-out test evaluation, and artifact generation.

### Specify dataset and output directories

```bash
python -m src.train --data-root /path/to/echonet-dynamic --output-dir ./echonet_results
```

### Run a small pipeline check first

Before a full experiment, run a reduced experiment:

```bash
python -m src.train --config configs/kaggle_smoke.yaml --data-root /path/to/echonet-dynamic --output-dir ./echonet_pilot
```

This smoke run checks the pipeline; it is not a performance benchmark.

### Train a single-frame U-Net

The independent-frame workflow trains a local U-Net on the selected annotated ED and ES frames. It starts from scratch by default; optionally initialize it from a compatible paired local U-Net checkpoint with `--paired-init-checkpoint /path/to/best_local_unet_echonet.pth`. Paired training remains the default. For a bounded validation-only run:

```bash
python -m src.train --config configs/single_frame_kaggle_smoke.yaml --data-root /path/to/echonet-dynamic --output-dir ./single_frame_pilot
```

Use `configs/single_frame_full.yaml` for a full run, or `--training-mode single_frame` to override a preset. The checkpoint, per-frame predictions, segmentation metrics and bounded diagnostic plots are saved in the output directory. Validation-only metrics are development diagnostics because validation selects the checkpoint. The current preparation also requires a clinical EF label even though this training objective does not use it. See [methodology](methodology.md#single-frame-training).

## Run on Kaggle

Open [`notebooks/01_kaggle_training.ipynb`](notebooks/01_kaggle_training.ipynb) in a Kaggle Notebook, attach the EchoNet-Dynamic dataset, and select a GPU. Set the input path, exact dataset version, and a Git commit containing this notebook and its supporting files in the settings cell. Set `TRAINING_MODE = "single_frame"` for the independent-frame presets; the default is `"paired"`. To fine-tune from a prior paired run, attach its output and set `PAIRED_INIT_CHECKPOINT` to its full checkpoint file, for example `/kaggle/input/YOUR_PAIRED_OUTPUT/echo_ef_full_01/best_local_unet_echonet.pth`. Leave it `None` for scratch training. Smoke and full runs initialize independently from that file. The notebook clones the repository when needed; cloning and installing dependencies require internet. Alternatively, provide an existing clean Git checkout at the selected commit and disable installation if its dependencies are already available. A fresh clone contains only committed and pushed changes.

Run the cells in order. Edit `SMOKE_OVERRIDES` and `FULL_OVERRIDES` in the notebook's experiment settings cell to change training, model, and diagnostic parameters in Kaggle. The dictionaries override their selected YAML presets; remove a key to inherit it from the preset. Run that cell again after edits and check the printed resolved settings. Generated YAML files are kept in `/kaggle/working` outside the clean checkout. Dataset and output paths are set separately in the checkout cell; `None` split limits mean all rows in that split.

The bounded default uses `configs/kaggle_smoke.yaml` for paired mode or `configs/single_frame_kaggle_smoke.yaml` for single-frame mode, checks metadata and splits, and invokes `python -m src.train`. It saves the dataset version, revision, settings, log, model source, usable counts, checkpoint, predictions and summary under the chosen `/kaggle/working` output directory. Use a fresh directory for each attempt; increase `train_limit` or `val_limit` in the notebook if a split has no usable records.

Set `KEEP_MODEL_FILES = False` in the notebook to remove the checkpoint and state dictionary after a successful smoke or full run. Results, logs and provenance remain; the summary can still mention the removed checkpoint path. Keep model files if you intend to reuse the model for inference. The wrapper also exposes this choice as `--discard-model-files`.

The bounded default trains and evaluates on the official training and validation splits only; it does not decode or evaluate test studies. The validation set also selects the checkpoint, so these metrics are development diagnostics, not independent performance estimates. Set `RUN_FULL = True` for the optional full experiment with `configs/full.yaml` or `configs/single_frame_full.yaml`, according to the selected mode, and a separate output directory; that run evaluates the official test split. The wrapper enforces these split policies regardless of preset. Save the notebook version with outputs and retain both directories. Hosted runs are documented in [results](docs/results.md#kaggle-paired-frame-held-out-tests--2026-12-24).

The bounded wrapper can also be run directly:

```bash
python -m scripts.kaggle_smoke --data-root /path/to/echonet --dataset-version "dataset slug and exact version" --output-dir /path/to/new/output
```

### Trace one study

Use a training or validation study during development:

```bash
python -m src.trace_subject --data-root /path/to/echonet --study-id STUDY_ID --output-dir ./study_trace
```

The trace uses the training preprocessing and writes `trace.json` and, for a usable pair, `overlay.png`. Add `--image-size` if the run used a nondefault size, and optionally `--predictions-csv /path/to/validation_predictions.csv` to check saved results against the split and frame selection. A missing prediction does not establish that the study was excluded from a previous run. The Kaggle wrapper is [`notebooks/02_kaggle_trace_subject.ipynb`](notebooks/02_kaggle_trace_subject.ipynb).

### Review single-frame predictions across videos

Use a single-frame checkpoint and the bounded development settings in `configs/video_smoke.yaml`:

```bash
python -m src.video_workflow --config configs/video_smoke.yaml --data-root /path/to/echonet --checkpoint /path/to/best_single_frame_local_unet_echonet.pth --output-dir ./video_review
```

The default processes up to three validation videos and 120 frames each. Edit the YAML to select study IDs, change limits, tune detection settings or choose `ef_source: paired`; the latter also requires `--paired-checkpoint` and, for Milesial, `--model-repo`. Use `--video /path/to/video.avi` in place of `--data-root` for an unlabeled video. The output includes frame and beat tables, selected-pair overlays, area plots, bounded review videos, trace metadata and cohort EF summaries. Review videos use the single-frame contour; pair overlays use the chosen EF model. The notebook [`03_kaggle_trace_video.ipynb`](notebooks/03_kaggle_trace_video.ipynb) can load a single-frame checkpoint or train one from scratch and has separate full-training and full-video opt-ins. To use paired initialization, train with notebook 1 first and load its single-frame checkpoint in notebook 3; notebook 3's paired checkpoint setting selects the separate EF model. The official test split is reserved for final evaluation.

The selection settings and intermediate-frame predictions have not been validated on real videos. A bounded prefix represents only the decoded portion; invalid frame rates prevent time-based selection. Clinical EF is a study-level comparison, and estimated volumes are relative pixel³. See [methodology](methodology.md#single-frame-video-inference-and-beat-selection).

### Paired-frame sensitivity trace

The earlier paired sensitivity analysis remains available independently:

```bash
python -m src.trace_video --data-root /path/to/echonet --study-id STUDY_ID --checkpoint /path/to/best_checkpoint.pth --output-dir ./video_trace --image-size 112 --simpson-discs 20
```

Add `--max-frames 120` for a bounded run, or `--model-repo PATH` for a matching Milesial checkout. Intermediate-frame estimates are exploratory: the paired model was trained on ED and ES images, and changing one input can change both outputs. See [the method and limitations](methodology.md#exploratory-video-frame-sensitivity).

## Configuration

The main defaults match the original notebook and are defined in `src/config.py`. Edit or copy `configs/kaggle_smoke.yaml` for a bounded train/validation run and `configs/full.yaml` for a full local or Kaggle run. Both expose the training settings; YAML or existing JSON values override defaults, and explicit CLI options take precedence. Keys match CLI option names with underscores, for example `batch_size` and `disable_amp`. Null paths use automatic discovery and the default output directory; supply environment-specific paths through `--data-root` and `--output-dir`. Null limits use all rows in the corresponding official split. Unknown keys and some invalid values are rejected.

Run `python -m src.train --help` for all options and defaults.

Early stopping is disabled by default for every paired architecture and the single-frame U-Net. To enable it, set `early_stopping: true` and optionally `early_stopping_patience: 10` in the YAML preset, or pass `--early-stopping --early-stopping-patience 10`. Training stops after the configured number of consecutive epochs without a strict improvement in validation loss; the default patience is 10. The best validation checkpoint is still restored for evaluation. Set these keys in the Kaggle notebook overrides for each run you want to stop early; a short smoke run may finish before patience is reached.

Use `--validation-only` for a train/validation development run, `--progress auto|on|off` to control progress bars, `--plots off` to suppress figures, and `--max-plot-examples N` to bound study examples. Summaries, predictions and checkpoints are still saved with plots disabled. Auto progress hides bars when output is redirected.

## Code organization

`src/data/` handles source files, paired-study preparation, and loaders;
`src/models/` contains model implementations and construction; `src/training/`
contains the training loop and objectives; and `src/evaluation/` handles
prediction, diagnostics, and reporting. `src/train.py` remains the shared
entry point and `src/config.py` owns the defaults. The previous `src.dataset`,
`src.evaluate`, and `src.losses` imports remain available as compatibility
exports. Focused regression tests live in `tests/` and run with
`python -m unittest discover -s tests`.

Bounded CPU runs on synthetic videos have exercised the local U-Net and an actual
Milesial checkout, including checkpoint restoration and a seven-disc hard-mask
check. See the [verification record](docs/development/session_logs/2026-12-20-config-external-unet-pilot.md)
for settings, artifacts, and limitations. The [Kaggle run record](docs/results.md#kaggle-paired-frame-held-out-tests--2026-12-24) reports held-out results for four paired-frame models.

## Outputs

The output directory contains the best checkpoint and state dictionary, `test_predictions.csv` (or `validation_predictions.csv` for a validation-only run), `run_summary.txt`, training curves, and diagnostic plots. Some plots require sufficient valid predictions or both target classes. Use a fresh output directory for each run. Zero and negative EF estimates are not excluded solely for their sign. The evaluated split's summary reports ESV ≥ EDV counts for soft and hard masks, including comparable and unavailable counts; see the [evaluation method](methodology.md#training-and-evaluation).

## Results

See [results by method](docs/results.md) for the historical U-Net baseline, current evidence, and [where to place Kaggle exports](docs/results.md#import-a-kaggle-run). The [method expansion plan](docs/development/implementation_plan.md#proposed-method-expansion) describes how to add segmentation variants and a video workflow.

## References and acknowledgements

1. Ouyang, D. et al. **Video-based AI for beat-to-beat assessment of cardiac function.** *Nature* (2020). [https://doi.org/10.1038/s41586-020-2145-8](https://doi.org/10.1038/s41586-020-2145-8)
2. **EchoNet-Dynamic** dataset and project resources: [official repository](https://github.com/echonet/dynamic) · [project website](https://echonet.github.io/dynamic/).
3. **Milesial/Pytorch-UNet:** [upstream implementation](https://github.com/milesial/Pytorch-UNet), available as an explicit model selection.


Please follow the EchoNet-Dynamic dataset's own access and use conditions when obtaining or sharing the data. The dataset is not bundled in this repository.

Model choices are `local_unet` (default), `milesial_unet`, `unet_plus_plus`, `deeplabv3_plus`, and `nnunet_2d`. Set `architecture` in a YAML preset or use `--architecture`. In the Kaggle notebook, set `architecture` to `deeplabv3_plus` in `SMOKE_OVERRIDES` and, if using the full run, `FULL_OVERRIDES`. U-Net++ is a compact local implementation without deep supervision. DeepLabV3+ uses a compact local encoder and is trained from scratch. The nnU-Net option uses the upstream dynamic network architecture with fixed settings, not the self-configuring nnU-Net framework; see [methodology](methodology.md#network-input-and-output).
