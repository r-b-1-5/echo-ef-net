# EchoNet-Dynamic: Left Ventricular Segmentation and Ejection Fraction Estimation

A project that uses a U-Net to segment the left-ventricular (LV) cavity in paired end-diastolic (ED) and end-systolic (ES) echocardiography frames from **EchoNet-Dynamic**, then estimates ejection fraction (EF) from the predicted masks using a single-view Simpson approximation with 20 discs by default.

> **Research use only.** This implementation is an experimental reproduction of a notebook workflow. It is not a clinically validated tool and must not be used for diagnosis or treatment decisions.

See [methodology.md](methodology.md) for the method and limitations.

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
python -m src.train
```

This starts preprocessing, model construction, training, best-checkpoint restoration, held-out test evaluation, and artifact generation.

### Specify dataset and output directories

```bash
python -m src.train --data-root /path/to/echonet-dynamic --output-dir ./echonet_results
```

### Run a small pipeline check first

Before a full experiment, run a reduced experiment:

```bash
python -m src.train --epochs 2 --train-limit 120 --val-limit 30 --test-limit 15
```

This smoke run checks the pipeline; it is not a performance benchmark.

## Run on Kaggle

Open [`notebooks/01_kaggle_training.ipynb`](notebooks/01_kaggle_training.ipynb) in a Kaggle Notebook, attach the EchoNet-Dynamic dataset, and select a GPU. Set the input path, exact dataset version, and a Git commit containing this notebook and its supporting files in the settings cell. The notebook clones the repository when needed; cloning and installing dependencies require internet. Alternatively, provide an existing clean Git checkout at the selected commit and disable installation if its dependencies are already available. A fresh clone contains only committed and pushed changes.

Run the cells in order. The bounded default uses `configs/kaggle_smoke.json`, checks metadata and splits, and invokes `python -m src.train`. It saves the dataset version, revision, settings, log, model source, usable counts, checkpoint, predictions and summary under the chosen `/kaggle/working` output directory. Use a fresh directory for each attempt; increase limits in a committed config if a split has no usable records.

The smoke run evaluates part of the official test split; inspecting results can compromise its independence for final evaluation. Set `RUN_FULL = True` for the optional full experiment with `configs/full.json` and a separate output directory. Save the notebook version with outputs and retain both directories. Hosted execution has not been verified.

The bounded wrapper can also be run directly:

```bash
python -m scripts.kaggle_smoke --data-root /path/to/echonet --dataset-version "dataset slug and exact version" --output-dir /path/to/new/output
```

## Configuration

The main defaults match the original notebook and are defined in `src/config.py`. Pass `--config configs/kaggle_smoke.json` or `--config configs/full.json` to `python -m src.train`; these JSON objects override defaults, and explicit CLI options take precedence. Keys match CLI option names with underscores, for example `batch_size` and `disable_amp`. Paths are supplied separately through `--data-root` and `--output-dir`. The empty full config uses all defaults and all official split rows. Unknown keys and some invalid values are rejected.

Run `python -m src.train --help` for all options and defaults.

## Code organization

`src/data/` handles source files, paired-study preparation, and loaders;
`src/models/` contains model implementations and construction; `src/training/`
contains the training loop and objectives; and `src/evaluation/` handles
prediction, diagnostics, and reporting. `src/train.py` remains the shared
entry point and `src/config.py` owns the defaults. The previous `src.dataset`,
`src.evaluate`, and `src.losses` imports remain available as compatibility
exports. Focused regression tests live in `tests/` and run with
`python -m unittest discover -s tests`.

A bounded CPU pilot of the updated entry point completed with the local U-Net
on synthetic videos, including a seven-disc hard-mask check. See the [pilot
record](docs/development/session_logs/2026-12-19-review-fixes-pilot.md) for
settings, results, and limitations.

## Outputs

The output directory contains the best checkpoint and state dictionary, `test_predictions.csv`, `run_summary.txt`, training curves, and diagnostic plots. Some plots require sufficient valid predictions or both target classes.

## Reference results 

The table below records the reported test metrics from an earlier run of `revised-unet.ipynb`. The notebook and its run artifacts are unavailable in this checkout.

The saved run reports 7,460 usable training studies, 1,288 validation studies, and 1,276 test studies. The number of valid hard-mask EF estimates is unavailable.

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

These values describe the notebook's saved test evaluation and should not be interpreted as a guarantee that a new run will produce identical results. Hardware, dependency versions, model source, and execution conditions can affect reproducibility.

## References and acknowledgements

1. Ouyang, D. et al. **Video-based AI for beat-to-beat assessment of cardiac function.** *Nature* (2020). [https://doi.org/10.1038/s41586-020-2145-8](https://doi.org/10.1038/s41586-020-2145-8)
2. **EchoNet-Dynamic** dataset and project resources: [official repository](https://github.com/echonet/dynamic) · [project website](https://echonet.github.io/dynamic/).
3. **Milesial/Pytorch-UNet:** [upstream implementation](https://github.com/milesial/Pytorch-UNet), available as an explicit model selection.


Please follow the EchoNet-Dynamic dataset's own access and use conditions when obtaining or sharing the data. The dataset is not bundled in this repository.
