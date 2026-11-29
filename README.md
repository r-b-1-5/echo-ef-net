# EchoNet-Dynamic: Left Ventricular Segmentation and Ejection Fraction Estimation

A project that uses a U-Net to segment the left-ventricular (LV) cavity in paired end-diastolic (ED) and end-systolic (ES) echocardiography frames from **EchoNet-Dynamic**, then estimates ejection fraction (EF) from the predicted masks using a single-view, 20-disc Simpson approximation.

> **Research use only.** This implementation is an experimental reproduction of a notebook workflow. It is not a clinically validated tool and must not be used for diagnosis or treatment decisions.

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Model and training details](#model-and-training-details)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Run with Python](#run-with-python)
- [Run on Kaggle](#run-on-kaggle)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Reference results from the original notebook](#reference-results-from-the-original-notebook)
- [Limitations and interpretation](#limitations-and-interpretation)
- [References and acknowledgements](#references-and-acknowledgements)
- [License](#license)

## Highlights

- **Paired-frame segmentation:** uses ED and ES grayscale frames as a two-channel input and predicts LV/background logits for both phases.
- **Trace-derived masks:** reconstructs LV cavity masks from the EchoNet-Dynamic `VolumeTracings.csv` annotations.
- **Combined objective:** retains the notebook's Cross-Entropy, soft Dice, and differentiable Simpson-based EF error objective.
- **EF estimation:** reports soft-mask and hard-mask EF estimates using a single-view 20-disc approximation.
- **Official data splits:** uses the train, validation, and test assignments supplied in `FileList.csv`; it does not create a new random split.
- **Reusable execution:** supports a Python command-line entry point, configurable experiment settings, checkpoints, CSV results, and plots.
- **Kaggle workflow:** includes instructions for running the Python modules from a Kaggle Notebook with GPU acceleration.

## How it works



For each study, the preprocessing pipeline reads the annotated frames, reconstructs a binary LV cavity mask for each traced frame, and selects:

- **ED:** the frame with the largest traced LV mask area.
- **ES:** the frame with the smallest traced LV mask area.

The selected grayscale frames are stacked into a two-channel input. The corresponding masks are used as the ED and ES segmentation targets.

## Model and training details

### Network input and output

| Component | Description |
|---|---|
| Input | `(batch, 2, image_size, image_size)` |
| Input channel 0 | ED grayscale frame |
| Input channel 1 | ES grayscale frame |
| Output | `(batch, 4, image_size, image_size)` logits |
| Output channels 0–1 | ED background and LV classes |
| Output channels 2–3 | ES background and LV classes |
| Default image size | `112 × 112` pixels |

The model loader first attempts to use [Milesial's Pytorch-UNet](https://github.com/milesial/Pytorch-UNet). If that repository cannot be cloned or imported, the project uses the U-Net-compatible fallback implementation in [`src/models.py`](src/models.py).

### Objective

The default training objective is:

$$
\mathcal{L}_{total} = \mathcal{L}_{CE} + \mathcal{L}_{Dice} + \lambda_{EF}\left(\frac{\operatorname{MAE}(EF_{pred}, EF_{clinical})}{100}\right)
$$

where `lambda_EF` is controlled by `--ef-loss-weight` and defaults to `1.0`. The differentiable EF term uses soft LV probabilities and the configured number of Simpson discs (20 by default).

### Training and evaluation

The default training setup retains the notebook's main choices:

- AdamW optimizer (`learning_rate=1e-4`, `weight_decay=1e-5`).
- `ReduceLROnPlateau` learning-rate scheduler.
- Automatic mixed precision when CUDA is available; use `--disable-amp` to turn it off.
- Gradient clipping with a maximum norm of `1.0`.
- Horizontal-flip augmentation with probability `0.5` for the training split only.
- Best-checkpoint selection using the combined validation objective.

The held-out test evaluation reports global and per-frame Dice/IoU, EF MAE/RMSE/R², and metrics for the threshold-defined EF classification task. It also saves prediction tables and diagnostic plots.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── revised-unet.ipynb
└── src/
    ├── __init__.py
    ├── config.py       # Runtime configuration and command-line arguments
    ├── dataset.py      # CSV parsing, split handling, videos, tracing masks, datasets
    ├── models.py       # Milesial U-Net import and local fallback architecture
    ├── losses.py       # Segmentation losses and differentiable Simpson EF objective
    ├── training.py     # Training loop, validation, and checkpoint management
    ├── evaluate.py     # Test evaluation, metrics, plots, and run summary
    ├── utils.py        # Reproducibility, device helpers, and visualizations
    └── train.py        # Main Python entry point
```

Run the commands below from the repository root (the directory containing this `README.md`).

## Dataset

This project expects the EchoNet-Dynamic dataset to be available locally or attached as an input dataset in Kaggle. The required layout is:

```text
<DATA_ROOT>/
├── FileList.csv
├── VolumeTracings.csv
└── Videos/
    ├── <study-id>.mp4
    ├── ...
```

The loader searches for both CSV files and expects the `Videos/` directory alongside them. Video discovery currently uses `.mp4` files.

The CSV files must contain the following information (column matching is case-insensitive and supports the aliases implemented in `src/dataset.py`):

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

To avoid selecting the wrong dataset when multiple copies are attached, pass `--data-root` explicitly. The value may be a parent directory; the loader searches below it for `FileList.csv` and `VolumeTracings.csv`.

The official split labels in `FileList.csv` are preserved. Optional `--train-limit`, `--val-limit`, and `--test-limit` arguments select rows from the respective official splits using the configured random seed. Rows with missing videos, insufficient tracing frames, unreadable frames, or missing EF labels may subsequently be skipped during preprocessing, so the final usable sample count can be lower than a requested limit.

## Installation

### Requirements

- Python **3.10 or newer**
- PyTorch **2.0 or newer**
- NumPy, pandas, OpenCV, Matplotlib, and scikit-learn (installed through `requirements.txt`)
- Git for the optional Milesial U-Net clone fallback path

### Create an environment

Clone your repository, then enter its directory:

```bash
git clone https://github.com/your-username/echonet-lv-segmentation-ef.git
cd echonet-lv-segmentation-ef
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

> **Internet access and model loading:** `src/models.py` attempts to clone Milesial's Pytorch-UNet if it is not already present. If cloning or importing it fails, the included local U-Net-compatible fallback is used. The other Python dependencies must also be installed in the environment before running the project.

## Run with Python

Ensure the EchoNet-Dynamic dataset is in the expected layout, then run:

```bash
python -m src.train
```

This starts preprocessing, model construction, training, best-checkpoint restoration, held-out test evaluation, and artifact generation.

### Specify dataset and output directories

```bash
python -m src.train \
  --data-root /path/to/echonet-dynamic \
  --output-dir ./echonet_results
```

### Run a small pipeline check first

Before a full experiment, run a reduced experiment:

```bash
python -m src.train \
  --epochs 2 \
  --train-limit 120 \
  --val-limit 30 \
  --test-limit 15
```

This is a smoke run to check dataset discovery, preprocessing, training, checkpointing, and evaluation. It is **not** a replacement for the full experiment or a performance benchmark. Limits apply to rows selected from each official split before unusable records are filtered.

To inspect all currently available command-line options:

```bash
python -m src.train --help
```

## Run on Kaggle

The Python package is the execution entry point. You do not need to run the cells in the original notebook to train the refactored project.

### 1. Create a Kaggle Notebook

- Create a new Kaggle Notebook.
- Under **Notebook options**, select a GPU accelerator.
- Add the EchoNet-Dynamic dataset using **Add Input**.
- Also attach the project ZIP as a Kaggle Dataset, or use `git clone` if your Kaggle session has internet access and your repository is public (or otherwise accessible).

### 2. Extract the project ZIP

If you uploaded the project ZIP as a Kaggle Dataset, extract it into the writable working directory. Replace `your-project-zip-dataset` and the ZIP filename with the dataset folder and archive name shown in your Kaggle Notebook's **Input** panel:

```python
!unzip -q /kaggle/input/your-project-zip-dataset/echonet_unet_project.zip -d /kaggle/working/
%cd /kaggle/working/echonet_unet_project
```

If you are cloning the GitHub repository instead, replace `your-username` with your GitHub account name and use:

```python
!git clone https://github.com/your-username/echonet-lv-segmentation-ef.git /kaggle/working/echonet_unet_project
%cd /kaggle/working/echonet_unet_project
```

### 3. Install dependencies

```python
!python -m pip install -r requirements.txt
```

Kaggle images commonly include PyTorch already. If the installed version satisfies the requirement, pip should not need to replace it. If you need to install or change the PyTorch CUDA build, follow the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

### 4. Run a smoke experiment

```python
!python -m src.train --epochs 2 --train-limit 120 --val-limit 30 --test-limit 15
```

Check the logs and confirm that the run reaches test evaluation and writes files to the output directory.

### 5. Run the full experiment

```python
!python -m src.train
```

If automatic discovery finds multiple EchoNet-Dynamic copies, replace `your-echonet-dataset-folder` with the correct Kaggle input directory:

```python
!python -m src.train --data-root /kaggle/input/your-echonet-dataset-folder
```

### 6. Download the results

By default, when `/kaggle/working` exists, outputs are saved to:

```text
/kaggle/working/echonet_results/
```

Kaggle input datasets are read-only; `/kaggle/working` is the writable location for checkpoints and results. After the run, use the Notebook's output/files panel and save a Notebook version with outputs to retain the generated files.

## Configuration

The main defaults match the original notebook.

| Argument | Default | Description |
|---|---:|---|
| `--data-root` | Auto-discovered | Parent folder containing the dataset CSV files and `Videos/` |
| `--output-dir` | `./echonet_results` locally; `/kaggle/working/echonet_results` on Kaggle | Output directory |
| `--train-limit` | All rows | Maximum rows selected from the official training split |
| `--val-limit` | All rows | Maximum rows selected from the official validation split |
| `--test-limit` | All rows | Maximum rows selected from the official test split |
| `--seed` | `42` | Random seed used for sampling and reproducibility helpers |
| `--image-size` | `112` | Square frame and mask size |
| `--batch-size` | `8` | Batch size |
| `--epochs` | `50` | Number of training epochs |
| `--learning-rate` | `0.0001` | AdamW learning rate |
| `--weight-decay` | `0.00001` | AdamW weight decay |
| `--num-workers` | `0` | DataLoader worker count |
| `--disable-amp` | Off | Disable automatic mixed precision |
| `--simpson-discs` | `20` | Number of discs used for Simpson volume approximation |
| `--ef-loss-weight` | `1.0` | Weight applied to the scaled EF MAE term |
| `--task-ef-threshold` | `50.0` | EF percentage threshold used by the binary task |

The complete and authoritative list for the installed version is available through `python -m src.train --help`.

## Outputs

The run writes its files to the configured output directory. The following artifacts are generated:

| File | Description |
|---|---|
| `best_unet_echonet.pth` | Best validation checkpoint, including model/optimizer state, epoch, and training history |
| `best_unet_echonet_state_dict.pth` | State dictionary of the model restored from the best checkpoint |
| `test_predictions.csv` | Study-level clinical EF, soft/hard Simpson EF, EDV/ESV estimates, metadata, and threshold-task labels |
| `run_summary.txt` | Device, model source, usable split counts, best validation objective, and test metrics |
| `training_curves.png` | Training and validation objective/component curves |
| `learning_rate.png` | Learning-rate schedule |
| `pipeline_flowchart.png` | Saved workflow schematic |
| `example_training_pair.png` | Example ED/ES pair and reference masks |
| `example_raw_video_frame.png` | Example raw video frame inspected during preprocessing |
| `reference_simpson_geometry.png` | Reference-mask Simpson geometry check |
| `volume_ef_distributions.png` | Estimated EDV, ESV, and hard-mask EF distributions |
| `five_test_segmentation_examples.png` | Reference and predicted masks for up to five test studies |
| `predicted_ed_es_masks.png` | Predicted ED and ES masks for a held-out example |
| `simpson_disc_widths.png` | ED and ES disc widths for a held-out example |
| `ef_agreement_bland_altman.png` | EF agreement and Bland–Altman plots, when enough valid hard-mask estimates exist |
| `hfre_task_confusion_matrix.png` | Confusion matrix for the threshold-defined EF task, when valid estimates exist |
| `hfre_task_roc.png` | ROC curve for the threshold-defined EF task, when both target classes are present |

Some evaluation artifacts are conditional. For example, the ROC curve is generated only when the evaluated subset contains both target classes; EF agreement plots require enough valid hard-mask estimates.

## Reference results 

The table below reports the saved metrics from the original execution in [`notebooks/revised-unet.ipynb`](notebooks/revised-unet.ipynb). 

The saved run reports 7,460 usable training studies, 1,288 validation studies, and 1,276 test studies.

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

## Limitations and interpretation

- **Single-view estimate:** EF is approximated from one echocardiographic view using a 20-disc method. It is not the biplane Simpson method used in many clinical workflows.
- **Relative volumes:** EDV and ESV are reported in relative pixel³ units because this dataset workflow does not apply physical pixel spacing. They are not clinical volumes in millilitres.
- **Task-defined threshold:** the default `EF < 50%` cutoff is used for the notebook's binary classification experiment. It is configurable and should not be treated as a clinical diagnosis or decision threshold.
- **Model generalization:** performance on the EchoNet-Dynamic test split does not establish performance on other datasets, scanners, institutions, patient groups, or acquisition protocols.
- **Research status:** outputs require independent validation before any clinical interpretation or deployment.

## References and acknowledgements

1. Ouyang, D. et al. **Video-based AI for beat-to-beat assessment of cardiac function.** *Nature* (2020). [https://doi.org/10.1038/s41586-020-2145-8](https://doi.org/10.1038/s41586-020-2145-8)
2. **EchoNet-Dynamic** dataset and project resources: [official repository](https://github.com/echonet/dynamic) · [project website](https://echonet.github.io/dynamic/).
3. **Milesial/Pytorch-UNet:** [upstream implementation](https://github.com/milesial/Pytorch-UNet), which the model loader attempts to import before using the included fallback.


Please follow the EchoNet-Dynamic dataset's own access and use conditions when obtaining or sharing the data. The dataset is not bundled in this repository.
