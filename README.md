# EchoNet-Dynamic: Left Ventricular Segmentation and Ejection Fraction Estimation

Train two U-Nets from scratch on **EchoNet-Dynamic**. The first segments the left ventricle in video frames. Its area curve identifies end-diastolic (ED) and end-systolic (ES) frames. The second processes each selected pair to estimate ejection fraction (EF), end-diastolic volume (EDV) and end-systolic volume (ESV).

> **Research use only.** This implementation is an experimental reproduction of a notebook workflow. It is not a clinically validated tool and must not be used for diagnosis or treatment decisions.

Start with the [two-stage pilot](#two-stage-pilot) or [Kaggle notebook](notebooks/01_kaggle_training.ipynb). Standalone segmentation runs remain available. See [methodology.md](methodology.md) for the assumptions and limitations.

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
| `FileList.csv` | EDV and ESV for direct or joint training. EF can be derived when absent. Simpson-only training also accepts EF alone. |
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

### Two-stage pilot

```bash
python -m src.train --config configs/two_stage_kaggle_smoke.json --data-root /path/to/echonet-dynamic --output-dir ./two_stage_pilot
```

This trains each network for one epoch on up to 16 training and 8 validation studies. Video evaluation uses at most 120 frames per validation study. A short run can produce zero accepted pairs. Check coverage and failure reasons before interpreting the estimates.

| CLI `--ef-method` or notebook `EF_METHOD` | Paired U-Net outputs |
|---|---|
| `both` (pilot default) | Shared decoder with the two outputs below |
| `simpson` | ED/ES masks for hard and soft Simpson EF and volumes in relative pixel³ |
| `direct` | Direct EF in percent and EDV/ESV in FileList units |

Both stages train on annotated frames. The top-level `validation_predictions.csv` reports the selected study estimate and side-by-side `first_`, `closest_` and `mean_` estimates. `all_beats.csv` lists every accepted ED/ES pair and its estimates by study, with flags for the first and closest pairs. See `run_summary.txt` for coverage and errors, and `examples/` for bounded visual checks. The `single_frame/` and `paired/` folders contain separate best checkpoints, training curves and annotated-frame diagnostics.

Use `configs/two_stage_full.json` only for an intentional full experiment. It trains from scratch for up to 50 epochs per network and evaluates the test videos without a frame cap. For the [two-stage method](methodology.md#two-stage-video-pipeline), only synthetic CPU pilots have been checked.

To replay a trusted run on a video without labels, retain both checkpoints and the root summary. The saved frame cap still applies.

```python
import torch
from src.evaluation.two_stage import load_pipeline, predict_video

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
selector, paired, config = load_pipeline("./two_stage_pilot", device)
info, beats = predict_video("study.avi", selector, paired, device, config)
print(info, beats[:1])
```

### Standalone paired training

The CLI retains paired training as its default when no training mode or preset is supplied.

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

The independent-frame workflow trains a local U-Net on the selected annotated ED and ES frames. Optional timing supervision encourages local area extrema at the annotated phases; enable it with `--timing-supervision` or `TIMING_SUPERVISION = True` in notebook 01. This experimental surrogate does not directly optimize the beat detector. See [methodology](methodology.md#single-frame-training). It starts from scratch by default; optionally initialize it from a compatible paired local U-Net checkpoint with `--paired-init-checkpoint /path/to/best_local_unet_echonet.pth`. Paired training remains the default. For a bounded validation-only run:

```bash
python -m src.train --config configs/single_frame_kaggle_smoke.yaml --data-root /path/to/echonet-dynamic --output-dir ./single_frame_pilot
```

Use `configs/single_frame_full.yaml` for a full run, or `--training-mode single_frame` to override a preset. The checkpoint, per-frame predictions, segmentation metrics and bounded diagnostic plots are saved in the output directory. Validation-only metrics are development diagnostics because validation selects the checkpoint. The current preparation also requires a clinical EF label even though this training objective does not use it. See [methodology](methodology.md#single-frame-training).

## Run on Kaggle

Open [`notebooks/01_kaggle_training.ipynb`](notebooks/01_kaggle_training.ipynb), attach the dataset and select a GPU. Set the input path, exact dataset version and a Git commit containing the notebook and supporting code. Remote cloning requires a pushed commit and internet. Alternatively provide a clean checkout at that revision and disable installation if dependencies are available.

Leave `TRAINING_MODE = "two_stage"`, `EF_METHOD = "both"` and `RUN_FULL = False` for the pilot. Both networks start from scratch. The standalone modes are `paired` and `single_frame`. Only standalone `single_frame` accepts an optional `PAIRED_INIT_CHECKPOINT` pointing to a compatible full paired segmentation checkpoint.

In two-stage mode, set `VIDEO_PAIR_SELECTION` to `"first"`, `"mean"`, or `"closest"`. The last option uses labeled frames and is an annotation-assisted comparison, not label-free inference. Set `SMOKE_MAX_VIDEO_FRAMES = None` to process the whole decodable video in the pilot; the full-run default is already `None`. Full-video inference retains decoded frames and probabilities in memory.

Run the cells in order. Edit `SMOKE_OVERRIDES` and `FULL_OVERRIDES` to override the selected preset. Rerun the cell and check the printed settings. Generated YAML files are kept in `/kaggle/working` outside the checkout. A split limit of `None` selects all rows.

The wrapper checks metadata and splits and invokes `python -m src.train` once per experiment. Use a fresh output directory for each attempt. Retain the dataset version, revision, settings, logs, model sources, usable counts, checkpoints, predictions and summaries.

Set `KEEP_MODEL_FILES = False` in the notebook to remove the checkpoint and state dictionary after a successful smoke or full run. Results, logs and provenance remain; the summary can still mention the removed checkpoint path. Keep model files if you intend to reuse the model for inference. The wrapper also exposes this choice as `--discard-model-files`.

The wrapper excludes test videos from the pilot. Validation selects checkpoints, so its metrics are development diagnostics. Setting `RUN_FULL = True` starts a separate experiment that evaluates the official test split. [Earlier hosted results](docs/results.md#kaggle-paired-frame-held-out-tests--2026-12-24) cover standalone paired models.

The bounded wrapper can also be run directly:

```bash
python -m scripts.kaggle_smoke --config configs/two_stage_kaggle_smoke.json --data-root /path/to/echonet --dataset-version "dataset slug and exact version" --output-dir /path/to/new/output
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

Each training stage saves the best checkpoint and state dictionary, `test_predictions.csv` (or `validation_predictions.csv` for a validation-only run), `run_summary.txt` and optional plots. Use a fresh output directory for each run. Zero and negative EF estimates are retained. See the [two-stage pilot](#two-stage-pilot) for video outputs and the [evaluation method](methodology.md#training-and-evaluation) for segmentation metrics.

## Results

See [results by method](docs/results.md) for the historical U-Net baseline, current evidence, and [where to place Kaggle exports](docs/results.md#import-a-kaggle-run). The [method expansion plan](docs/development/implementation_plan.md#proposed-method-expansion) describes how to add segmentation variants and a video workflow.

## References and acknowledgements

1. Ouyang, D. et al. **Video-based AI for beat-to-beat assessment of cardiac function.** *Nature* (2020). [https://doi.org/10.1038/s41586-020-2145-8](https://doi.org/10.1038/s41586-020-2145-8)
2. **EchoNet-Dynamic** dataset and project resources: [official repository](https://github.com/echonet/dynamic) · [project website](https://echonet.github.io/dynamic/).
3. **Milesial/Pytorch-UNet:** [upstream implementation](https://github.com/milesial/Pytorch-UNet), available as an explicit model selection.


Please follow the EchoNet-Dynamic dataset's own access and use conditions when obtaining or sharing the data. The dataset is not bundled in this repository.

Standalone paired model choices are `local_unet` (default), `milesial_unet`, `unet_plus_plus`, `deeplabv3_plus`, and `nnunet_2d`. Use `--architecture` or set `TRAINING_MODE = "paired"` and edit `architecture` in the notebook overrides. See [methodology](methodology.md#network-input-and-output).
