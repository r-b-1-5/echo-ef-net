# Methodology

## Two-stage video pipeline

The `two_stage` experiment fits two local U-Nets independently from scratch on the same prepared studies. Official split assignments and training-only augmentation are shared. Each network has its own optimizer, validation-loss checkpoint and optional early stopping. The epoch limit applies to each. No gradients pass through frame selection.

1. **Frame selection.** Train the [single-frame segmenter](#single-frame-training) on the two annotated LV masks per study. At inference, segment the video in batches and apply the [area-based beat detector](#single-frame-video-inference-and-beat-selection). The default network learns segmentation; optional timing supervision also encourages annotated phases to be local area extrema. Phase indices come from the area curve and detector.
2. **Paired estimation.** Train on grayscale annotated ED and ES images in that order. This preserves the correspondence between images and mask targets. During video evaluation, supply the original grayscale images at the predicted indices. Mistimed or atypical pairs can create a distribution shift. The annotated-pair evaluation in `paired/` isolates this stage from phase selection.

### Paired outputs

- `simpson` uses the [paired segmentation objective](#objective) and estimates volumes in relative pixel³ from the two predicted masks.
- `direct` produces three decoder maps. Spatial averaging gives three scores. EF is 100 times its score, in percent. EDV and ESV are 100 times the softplus of their respective scores in FileList units. The loss is the mean of the three absolute errors divided by 100. This fixed scaling assumes comparable numerical ranges. Direct EF is unconstrained and can disagree with the EF implied by the predicted volumes.
- `both` shares the second U-Net's decoder across four segmentation logits and three regression maps. The loss is the paired segmentation objective including its soft Simpson EF term, plus `direct_loss_weight` times the direct loss (weight 1 by default). This compares two readouts of one jointly trained model. Separate training runs are needed to compare the individual objectives.

Direct and joint runs require finite EDV > 0 and ESV ≥ 0. Invalid volume labels exclude the study from both stages. The shared preparation uses the released EF where available and derives missing EF as 100 × (EDV − ESV) / EDV. A supplied EF in [0, 1] is interpreted as a fraction. Derived EF is already a percentage. Volume-order inversions remain in the results. FileList and model-grid volumes have different units and are never subtracted from one another.

### Video evaluation

The restored models evaluate each usable validation study for pilots or test study for full runs. `video_pair_selection` chooses the study estimate: `first` uses the first accepted pair; `mean` averages each output across all accepted pairs, requiring that output to be finite for every pair; and `closest` selects the accepted pair minimizing the sum of absolute ED and ES frame errors relative to the annotated frames (ties use the earlier pair). Both annotations must be within the decoded video. Closest selection uses reference labels and is an annotation-assisted, potentially optimistic comparison, not label-free inference. No accepted pair or unavailable references leave the corresponding estimate missing. The predictions table retains first, closest and mean outputs side by side, while `all_beats.csv` lists every accepted pair and its estimates. For mean there is no single selected frame pair. Bounded plots show the first pair. The standalone video review below uses a different first-valid rule.

Coverage uses the prepared study count. Timing errors compare each in-prefix annotation with the nearest detected phase of that type across accepted beats. These independently matched phases can differ from the selected coherent pair. Clinical labels are study-level targets. Direct MAEs require a complete finite triple. Hard Simpson MAE uses finite estimates. Soft EF is saved raw and clipped to 0–100 for MAE, which is unavailable if any selected pair has nonfinite soft EF. Joint runs also compare direct and hard EF on their matched subset. Check coverage before comparing errors. These choices have only been exercised on synthetic data.

## Method 1 — Segmentation-based EF

The implemented U-Net pipeline estimates EF from paired ED and ES masks. U-Net++, DeepLabV3+, and an nnU-Net-derived network are segmentation alternatives. A comparison should record any changes to phase inputs, mask targets, preprocessing, training objective, and EF estimation.

### Single-frame training

With `training_mode: single_frame`, the same study preparation and official splits select ED and ES, then each selected image and mask becomes an independent example retaining study ID, phase and frame index. The current shared preparation requires a finite clinical EF label and two usable annotated frames per study, even though EF is not used by the single-frame objective. Study IDs appearing in multiple official splits are rejected.

A local U-Net has one grayscale input channel and two background/LV output logits. It is initialized from scratch by default; alternatively, a compatible paired local U-Net checkpoint initializes it. The two input-channel kernels are summed, the corresponding ED and ES output-head weights and biases are averaged, and the remaining weights and batch-normalization state are copied. This is an initialization heuristic, not an equivalent paired-model prediction: the resulting network is fine-tuned on independent frames with a fresh optimizer and scheduler. The source checkpoint's path and hash and the transfer method are recorded; older checkpoints may not record their training image size. By default, training uses cross-entropy plus per-frame soft Dice loss, without an EF term. It uses the same optimizer, scheduler, training-only horizontal flips, gradient clipping and optional AMP settings as paired training. The checkpoint minimizes validation segmentation loss by default (or the combined objective when timing supervision is enabled) and records the model contract, initialization, settings and project revision/dirty status. After restoration, the selected split reports global foreground Dice/IoU and per-frame means and standard deviations, with a prediction table and bounded visual examples. Validation-only evaluation uses the same data for selection and reporting. Predictions between annotated phases remain unvalidated.

Optional `timing_supervision` adds a weighted local area-ranking loss to single-frame training. For each annotated ED or ES frame, it compares the predicted soft foreground area, normalized by image area, with frames at `±timing_window_frames` (default 3); ED is encouraged to be larger and ES smaller, with a hinge margin of 0.01 of image area. Each batch averages its usable neighbor comparisons; epoch timing loss averages batch losses weighted by frame count. `timing_loss_weight` defaults to 1.0. The same spatial flip applies to a phase and its neighbors. Negative or unreadable neighbor indices and comparisons crossing the opposite annotated phase are excluded; training and validation report coverage and timing loss. A split with no usable neighbors fails rather than silently omitting supervision. Validation checkpoint selection uses the combined loss; test frames are not used for timing training or checkpoint selection.

This assumes the annotated frames are local extrema within the selected window. Annotations are chosen from traced masks and need not coincide exactly with true local extrema. The surrogate operates on soft areas and does not differentiate through the hard-mask smoothing, prominence and beat-pairing detector. Compare detected-phase timing and coverage as well as segmentation metrics on held-out data; improvement is not established.

Transfer requires the complete paired checkpoint with matching local U-Net source and compatible tensors; a standalone state dictionary is insufficient. The source hash accepts equivalent LF and CRLF line endings. If the checkpoint records an image size, it must match the new training grid. If it does not, compatibility is reported as unknown and the original training record should be checked. The [full local U-Net checkpoint from 2026-12-24](docs/development/session_logs/2026-12-24-single-frame-paired-initialization.md) lacks this metadata; its separate run provenance records 112 × 112 inputs. A reused checkpoint's prior training and selection data must also be considered when interpreting subsequent test results.

### Single-frame video inference and beat selection

The video workflow decodes a prefix or complete video, applies the single-frame checkpoint in batches, and records foreground mask area for each frame. Non-finite or empty masks and index gaps break the area curve. A centered moving average is applied separately within valid segments. Interior maxima and minima are filtered by configurable prominence and phase separation; each accepted maximum is paired with an eligible following minimum before the next maximum, selecting the lowest eligible minimum if several occur. Time constraints use the video frame rate; an invalid frame rate prevents detection. Boundary cycles and ambiguous or rejected candidates are flagged. These settings are development defaults, not validated physiological thresholds.

EF uses hard-mask single-view Simpson volumes from either the single-frame model or a separately restored compatible paired checkpoint. For each study, the first valid accepted pair and the mean over all valid pairs are reported; invalid pairs remain in the beat table. ESV ≥ EDV alone does not exclude an estimate. Optional soft EF uses the same hard-valid pairs and clips the final study estimate to 0–100 for MAE. Cohort summaries report each flow's coverage and compare clinical EF on the matched labeled cohort, with separate raw-volume order diagnostics. Clinical EF is a study-level reference, not a per-beat label; volumes are relative pixel³.

New paired checkpoints record their training image size, which must match the single-frame grid. Historical checkpoints without this metadata remain loadable, but their grid compatibility is reported as unknown and must be checked against the training record. Model source hashes also accept the equivalent LF or CRLF checkout of the same source. Annotation timing coverage uses reference frames within the decoded prefix; references outside it are counted separately. Timing matching is independent of whether the reference-frame segmentation is finite.

Where usable annotations exist, the workflow reports global and per-frame segmentation metrics on selected annotated frames. For each reference ED or ES, it reports the nearest accepted phase of the same type, with signed error in frames and seconds; this is not beat-level accuracy because annotations do not cover every beat. In paired mode it also records paired-model EF on annotated frames for comparison with selected-frame EF. Annotation-free video inference does not require a clinical label. Video decoding stops at the first failed read; therefore a failed read or configured frame limit may leave only a prefix. Full-video inference currently retains decoded frames and probabilities in memory. Real-data, GPU and hosted-notebook validation remain open.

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

Early stopping is optional and disabled by default. When enabled, training stops after `early_stopping_patience` consecutive epochs without a strict improvement in validation loss (default 10); the best checkpoint is restored as usual. Paired models monitor the combined validation objective, while single-frame training monitors validation segmentation loss or, when enabled, the combined segmentation and timing loss. Patience counts epochs, so setting it changes the training protocol and should be recorded in comparisons.

The best validation checkpoint is restored before held-out test evaluation. The evaluation reports global and per-frame Dice/IoU and soft-mask EF MAE. Hard-mask EF MAE, RMSE, R², and threshold-defined classification metrics use finite hard-mask estimates; R² requires at least two valid estimates. The valid hard-mask count is reported. Prediction tables and diagnostic plots are also saved.

Zero or negative EF can occur when estimated ESV ≥ EDV; this can reflect mask, phase-selection, or volume-estimation problems. Do not exclude estimates solely for this condition from soft- or hard-mask metrics or the training objective. The existing reporting convention clips soft-mask EF to 0–100% but does not clip hard-mask EF; other existing validity checks still apply. Paired evaluation reports ESV ≥ EDV counts separately for soft and hard masks using raw estimated volumes before EF clipping, with counts of finite comparable pairs and pairs with unavailable or non-finite volumes. Raw volumes are saved in the predictions table. If a soft EF prediction is non-finite, its aggregate MAE is unavailable rather than calculated after silently dropping that study. The video workflow also reports these volume-order diagnostics for evaluated pairs.

With `--validation-only`, the test split is excluded from study preparation and evaluation, and the restored checkpoint is evaluated on validation instead. This is a development check: the same validation data also selects the checkpoint, so its metrics are not held-out estimates. The shared metadata files are read to identify the official splits.

For a hard-mask volume with `N` discs, at least `min(N, max(8, floor(N/2)))` bins must have valid width measurements; remaining bins are interpolated. Previously, the fixed minimum of eight made every estimate with fewer than eight discs invalid. Results with those settings can therefore change; the rule for eight or more discs is unchanged.

### Limitations and interpretation

- **Single-view estimate:** EF is approximated from one echocardiographic view using 20 discs by default. It is not the biplane Simpson method used in many clinical workflows.
- **Relative volumes:** Simpson EDV and ESV are reported in relative pixel³ because this workflow does not apply physical pixel spacing. The direct regression head instead learns the released labels' scale.
- **Task-defined threshold:** the default `EF < 50%` cutoff is used for the notebook's binary classification experiment. It is configurable and should not be treated as a clinical diagnosis or decision threshold.
- **Model generalization:** performance on the EchoNet-Dynamic test split does not establish performance on other datasets, scanners, institutions, patient groups, or acquisition protocols.
- **Research status:** outputs require independent validation before any clinical interpretation or deployment.

### Exploratory video frame sensitivity

The video trace holds the annotated ES image fixed while each video frame replaces ED, then holds annotated ED fixed while each frame replaces ES. It applies the respective phase-specific output head and recalculates both predicted masks and hard-mask EF for each pair. The annotated ED/ES pair is selected by the same mask-area rule as training. Frame offsets are relative to these annotated indices; failed hard-mask volume estimates remain missing. Relative volumes are in model-grid pixel³, and EF changes include changes in both model outputs, not just the volume of the varied frame.

This model was trained on paired ED/ES inputs, so other phase combinations are out of distribution and the two curves depend on both the fixed image and the output head. The trace is an exploratory sensitivity analysis, not validated frame detection or a ground-truth volume curve. Annotated frames do not provide ground-truth volumes at every frame. Multiple beats may appear in a video; extrema across the entire trace need not belong to one beat. Use development studies for method choices and reserve test studies for the selected evaluation.

## Method 2 — Spatiotemporal EF (proposed)

Separately, the [single-frame video workflow](#single-frame-video-inference-and-beat-selection) uses a trained single-frame U-Net to propose beat frames from predicted area curves. Its configurable EF source is either the single-frame masks or masks from a separately supplied paired checkpoint. Intermediate-frame predictions and detected beats require real-data validation.

A candidate design encodes sampled video frames with a convolutional network and passes their ordered features through an LSTM or BiLSTM to predict study-level EF. Clip length, frame sampling, temporal aggregation, and the training objective remain open. Start with the official train and validation splits for design choices and reserve the official test split for evaluation of the selected model.

## Implementation plan

The [implementation plan](docs/development/implementation_plan.md) records the tracing and Kaggle work and the proposed method expansion.
