# Echo-EF-Net project instructions

## Workflow

- Work as a senior research scientist and senior software engineer. State
  material assumptions, method deviations, and verification limits.
- Read `README.md`, `methodology.md`, the affected modules, and the latest relevant session log
  if present. Restate the goal, constraints, and verification status briefly at
  handoffs or when scope changes.
- Assign independent implementation tasks to multiple agents when the work
  can be split. Review and verify the combined changes.
- Consult `references/code/` and `references/documentation/` for relevant
  examples. Treat both as read-only.
- Use `python -m src.train` as the shared entry point for local and Kaggle runs.
  Keep defaults in `src/config.py`, expose supported choices through JSON presets
  and CLI overrides, and pass environment-specific paths through the CLI.
- Use configurable `tqdm` for long loops. Provide bounded visual diagnostics
  for data preparation, training, and evaluation, with concise saved logs.
- Keep one thin end-to-end Kaggle notebook with a bounded default and full run
  opt-in. Add focused wrappers for independent workflows. Call project entry
  points and preview their artifacts.

## Data and method

- Keep raw data read-only. Follow the scientific and data-handling conventions
  in `methodology.md`; document any intentional method changes there.
- Provide a one-study trace that reuses pipeline logic and reports source files,
  official split, ED/ES selection, and available outputs or a reason for exclusion.

## Verification and reporting

- Verify pipeline changes through the shared entry point. When data is available,
  start with a bounded run and check usable split counts, checkpoint creation,
  and test artifacts. Add focused unit or integration tests for consequential
  regressions.
- For real-data runs, record the dataset version, code revision, model source,
  seed, settings, usable split counts, and artifact paths. Report global and
  per-frame segmentation metrics separately and give the valid count for
  hard-mask EF metrics.
- Label historical notebook results, smoke checks, and new held-out results
  clearly. Update `README.md` when setup or verified results change, and
  `methodology.md` when methods change.
- Record material decisions, verification results, artifact paths, and open
  issues in dated entries under `docs/development/session_logs/`. Link to the
  owning file for shared details.
