# Echo-EF-Net implementation plan

The tracing and Kaggle workflow below is implemented. Synthetic verification and remaining limits are recorded in the [session log](session_logs/2026-12-20-trace-diagnostics-validation-pilot.md). The method expansion is proposed.

## Scope

Add study tracing, configurable progress and visual diagnostics, focused tests,
and a Kaggle trace notebook. Use `python -m src.train` for local and Kaggle
training. Preserve the scientific and data-handling conventions in
[methodology.md](../../methodology.md).

## Work and ownership

1. **Study trace · data agent.** Add `python -m src.trace_subject --data-root …
   --study-id … --output-dir …` with an optional `--predictions-csv`. Extract
   the existing per-study preprocessing so the trace and training use the same
   ID normalization, frame decoding, mask construction, ED/ES selection, and
   exclusion reasons. Decode only the requested study. Write `trace.json` with
   the source paths, official split, outcome, chosen frame indices, mask areas,
   and released EF when available. Save a labeled ED/ES overlay for a usable
   pair. Match saved predictions by study ID and validate split and frame IDs
   where supplied. Keep preprocessing outcomes and saved-run evidence distinct.
   A missing prediction leaves prior-run selection unknown unless a run record
   establishes it. [GigaTIME trace](../../references/code/replica-gigatime/src/gigatime/core/tracing/subject.py) · [omicsGAN trace](<../../references/code/omicsGAN data proc/src/omicsgan/tracing/patient.py>)
2. **Progress and diagnostics · pipeline agent.** Add `--progress {auto,on,off}`,
   `--plots {on,off}`, and `--max-plot-examples` through `src/config.py` and the
   existing JSON-to-CLI path. Keep current plot defaults and CLI override
   precedence. Use `tqdm` for split preparation and train, validation, and test
   loops. Keep plain split and epoch summaries in captured logs. Add a compact
   preprocessing summary with selected, usable, and skipped counts and reasons
   by official split. Reuse raw-frame and mask examples, training curves, and
   prediction and EF plots. Plot controls affect figures only. Integrate progress
   into the dataset loop after agreeing on the shared preprocessing interface.
   [omicsGAN progress control](<../../references/code/omicsGAN data proc/src/omicsgan/data/gdc.py>) · [GigaTIME visualization](../../references/code/replica-gigatime/src/gigatime/part1/reproduction/synthetic_visualization_trace.py)
3. **Kaggle and tests · verification agent.** Keep
   [`01_kaggle_training.ipynb`](../../notebooks/01_kaggle_training.ipynb) as the
   single end-to-end wrapper, with a bounded default, full run opt-in, and a
   small preview of saved outputs. Add `02_kaggle_trace_subject.ipynb` with one
   settings cell, a checked trace command, and a report and overlay preview.
   Use the existing pinned checkout and attached input conventions. Prepare
   temporary synthetic CSV and video fixtures and test through the public CLI.
   Start fixture work in parallel and connect the notebook once the trace
   arguments are agreed. [omicsGAN notebook display](<../../references/code/omicsGAN data proc/src/omicsgan/notebook.py>) · [omicsGAN offline test](<../../references/code/omicsGAN data proc/tests/integration/test_pipeline.py>) · [GigaTIME visualization notebook](../../references/code/replica-gigatime/notebooks/visualization/02_synthetic_visualization_trace.ipynb)
4. **Integration · lead agent.** Agree on CLI and artifact contracts before
   parallel edits. Review the combined changes and execute the acceptance checks
   below. Update [README.md](../../README.md) with commands, notebook links,
   and verified status. Record decisions, commands, results, artifacts, and open
   issues in the first dated entry under `docs/development/session_logs/`.

## Acceptance checks

- Trace a usable study and compare its ID, official split, ED/ES indices, and
  masks against training preprocessing for the same settings. Check an excluded
  study, an unknown ID, absent predictions, and duplicate or mismatched
  prediction rows.
- Check CLI overrides of JSON settings and progress modes with redirected
  output. Check that figure limits apply and that disabling plots still writes
  summaries, predictions, and checkpoints.
- Run one bounded CPU epoch through `python -m src.train` with synthetic inputs
  across all three official splits and the local U-Net. Enable explicit local
  selection if needed to keep the fixture offline. Verify usable counts,
  validation checkpoint creation and restoration, test study IDs and phase
  metadata, and required artifacts. Use synthetic results as engineering
  evidence.
- Validate both notebook files and exercise their entry points. When the real
  data and hosted runtime are available, run the bounded Kaggle check and inspect
  its artifacts. Follow the real-data reporting requirements in
  [AGENTS.md](../../AGENTS.md); label hosted and full runs according to what was executed.

## Proposed method expansion

The current plan for single-frame training and video review, including configurable EF source and smoke/full runs, is maintained in the [single-frame video plan](single-frame-video-plan.md). It is distinct from the proposed spatiotemporal EF model below.

1. **Establish the U-Net baseline.** Review the saved Kaggle run against its provenance and predictions, then add its result with the correct split and run status. Record the eligible cohort, phase selection, mask scoring, and EF calculation used for the baseline. [Results and Kaggle import](../results.md)
2. **Add segmentation variants.** Start with U-Net++ in the paired-frame pipeline after verifying its input and output contract. Plan the nnU-Net integration separately around its data, training, and inference interfaces. Map its mask outputs back to study IDs and ED/ES phases so the same metric definitions and Simpson evaluation can be applied. Document differences in the training recipe and any changes in the evaluated cohort.
3. **Prototype the video workflow.** Choose clip sampling, spatial encoder, temporal model, and the EF objective using train and validation data. Add a video loader and study-level predictions when the input contract is defined. Compare held-out EF results with the segmentation workflow on matched studies after model selection.

| Area | Planned organization |
|---|---|
| `src/train.py` and `src/config.py` | Keep one training command and configuration path. Let the entry point select the workflow once the video method is ready. |
| `src/data/` | Reuse source discovery, study IDs, and official splits. Keep paired-frame and video-clip loading in their own modules. |
| `src/models/` and `src/training/` | Add the segmentation variants and video models here. Factor out training code where the workflows share behavior. |
| `src/evaluation/` | Keep mask scoring and Simpson EF with segmentation. Share study-level EF metrics and report evaluated IDs and prediction coverage for both workflows. |
| `configs/` and `notebooks/` | Add presets as workflows land. Keep the Kaggle training notebook thin and invoke the shared command with the selected preset. |
| `docs/results.md` and `echonet_results/` | Track reported metrics and run provenance in the results page. Keep run exports and bulky artifacts in the ignored output directory or their source storage. |
