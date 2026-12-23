# Methodology

## Method 1 — Segmentation-based EF

The implemented U-Net pipeline estimates EF from paired ED and ES masks. U-Net++, DeepLabV3+, and an nnU-Net-derived network are segmentation alternatives. A comparison should record any changes to phase inputs, mask targets, preprocessing, training objective, and EF estimation.

### Paired-frame preprocessing

![Echo-EF-Net Pipeline](assets/flowchart.svg)

For each study, preprocessing decodes traced frames and reconstructs their binary LV cavity masks. It retains frames with readable images and nonempty masks on the model grid, then selects:

- **ED:** the frame with the largest traced LV mask area.
- **ES:** the frame with the smallest traced LV mask area.

Studies with fewer than two eligible frames or the same selected ED and ES frame are excluded. The selected grayscale frames are stacked into a two-channel input, with corresponding masks as targets. Study IDs, official split assignments, and ED/ES pairing are retained through filtering, preprocessing, and evaluation; raw dataset files are read-only.

### Model and training details

#### Network input and output

| Component | Description |
|---|---|
| Input | `(batch, 2, image_size, image_size)` |
| Input channel 0 | ED grayscale frame |
| Input channel 1 | ES grayscale frame |
| Output | `(batch, 4, image_size, image_size)` logits |
| Output channels 0–1 | ED background and LV classes |
| Output channels 2–3 | ES background and LV classes |
| Default image size | `112 × 112` pixels |

The default is the local implementation in [`src/models/unet.py`](src/models/unet.py). `--architecture milesial_unet --model-repo PATH` selects an existing clean Git checkout of [Milesial's Pytorch-UNet](https://github.com/milesial/Pytorch-UNet); its commit is recorded, and failures are not silently replaced with another model. Checkpoints contain the architecture, source and upstream revision where applicable. Restoration checks that metadata against the constructed model; older checkpoints lacking it require explicit migration. Local model provenance identifies its source file; retain the project revision and working-tree state with run records.

The `unet_plus_plus` option is a compact locally implemented nested U-Net with dense skip connections and a single output; deep supervision is disabled. The `deeplabv3_plus` option is a local, compact DeepLabV3+ implementation trained from scratch: it uses an output-stride-16 convolutional encoder, atrous spatial pyramid pooling (rates 6, 12, and 18 plus global pooling), and a low-level feature decoder. It uses group normalization and no pretrained backbone. The `nnunet_2d` option uses `PlainConvUNet` from dynamic-network-architectures with a fixed four-stage configuration and requires an image size divisible by 8. It uses this project’s paired input, loss, training and evaluation, not nnU-Net’s dataset planning, preprocessing, training or postprocessing. These options enable an architecture comparison, not a reproduction of the complete nnU-Net framework.

#### Objective

The default training objective is:

$$
\mathcal{L}_{total} = \mathcal{L}_{CE} + \mathcal{L}_{Dice} + \lambda_{EF}\left(\frac{\mathrm{MAE}(EF_{pred}, EF_{clinical})}{100}\right)
$$

where $\lambda_{EF}$ is controlled by `--ef-loss-weight` and defaults to 1.0. The differentiable EF term uses soft LV probabilities and the configured number of Simpson discs (20 by default).

#### Training and evaluation

The default training setup retains the notebook's main choices:

- AdamW optimizer (`learning_rate=1e-4`, `weight_decay=1e-5`).
- `ReduceLROnPlateau` learning-rate scheduler.
- Automatic mixed precision when CUDA is available; use `--disable-amp` to turn it off.
- Gradient clipping with a maximum norm of `1.0`.
- Horizontal-flip augmentation with probability `0.5` for the training split only.
- Best-checkpoint selection using the combined validation objective.

The best validation checkpoint is restored before held-out test evaluation. The evaluation reports global and per-frame Dice/IoU and soft-mask EF MAE. Hard-mask EF MAE, RMSE, R², and threshold-defined classification metrics use finite hard-mask estimates; R² requires at least two valid estimates. The valid hard-mask count is reported. Prediction tables and diagnostic plots are also saved.

The current calculation can include zero or negative hard-mask EF when ESV ≥ EDV. Such estimates can reflect mask, phase-selection, or volume-estimation problems and merit review. Reporting clips soft-mask EF to 0–100% but does not clip hard-mask EF. A planned evaluation change will mark ESV ≥ EDV cases invalid, exclude them from hard-mask EF and classification metrics, retain raw volumes and EF with invalid reasons, and save anomalies for future analysis. It will report valid and invalid counts, including reasons. This rule is not implemented and would change the evaluated cohort relative to earlier runs; it would not change the soft-mask training objective.

With `--validation-only`, the test split is excluded from study preparation and evaluation, and the restored checkpoint is evaluated on validation instead. This is a development check: the same validation data also selects the checkpoint, so its metrics are not held-out estimates. The shared metadata files are read to identify the official splits.

For a hard-mask volume with `N` discs, at least `min(N, max(8, floor(N/2)))` bins must have valid width measurements; remaining bins are interpolated. Previously, the fixed minimum of eight made every estimate with fewer than eight discs invalid. Results with those settings can therefore change; the rule for eight or more discs is unchanged.

### Limitations and interpretation

- **Single-view estimate:** EF is approximated from one echocardiographic view using 20 discs by default. It is not the biplane Simpson method used in many clinical workflows.
- **Relative volumes:** EDV and ESV are reported in relative pixel³ units because this dataset workflow does not apply physical pixel spacing. They are not clinical volumes in millilitres.
- **Task-defined threshold:** the default `EF < 50%` cutoff is used for the notebook's binary classification experiment. It is configurable and should not be treated as a clinical diagnosis or decision threshold.
- **Model generalization:** performance on the EchoNet-Dynamic test split does not establish performance on other datasets, scanners, institutions, patient groups, or acquisition protocols.
- **Research status:** outputs require independent validation before any clinical interpretation or deployment.

### Exploratory video frame sensitivity

The video trace holds the annotated ES image fixed while each video frame replaces ED, then holds annotated ED fixed while each frame replaces ES. It applies the respective phase-specific output head and recalculates both predicted masks and hard-mask EF for each pair. The annotated ED/ES pair is selected by the same mask-area rule as training. Frame offsets are relative to these annotated indices; failed hard-mask volume estimates remain missing. Relative volumes are in model-grid pixel³, and EF changes include changes in both model outputs, not just the volume of the varied frame.

This model was trained on paired ED/ES inputs, so other phase combinations are out of distribution and the two curves depend on both the fixed image and the output head. The trace is an exploratory sensitivity analysis, not validated frame detection or a ground-truth volume curve. Annotated frames do not provide ground-truth volumes at every frame. Multiple beats may appear in a video; extrema across the entire trace need not belong to one beat. Use development studies for method choices and reserve test studies for the selected evaluation.

## Method 2 — Spatiotemporal EF (proposed)

Separately, the [planned single-frame video workflow](docs/development/single-frame-video-plan.md) will train a single-frame U-Net from scratch on annotated ED/ES frames and propose beat frames from predicted area curves. Its configured EF source will be either the single-frame masks or masks from a separately supplied paired checkpoint. Intermediate-frame predictions and detected beats require validation; this workflow is not yet implemented.

A candidate design encodes sampled video frames with a convolutional network and passes their ordered features through an LSTM or BiLSTM to predict study-level EF. Clip length, frame sampling, temporal aggregation, and the training objective remain open. Start with the official train and validation splits for design choices and reserve the official test split for evaluation of the selected model.

## Implementation plan

The [implementation plan](docs/development/implementation_plan.md) records the tracing and Kaggle work and the proposed method expansion.
