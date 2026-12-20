# Full-run notebook preview — 2026-12-20

- Added a cell to the [Kaggle training notebook](../../../notebooks/01_kaggle_training.ipynb)
  that displays the full run's raw frame, training curves, and test segmentation
  examples when available. It reports missing previews and skips them when the
  full experiment is disabled. Plot generation remains configurable.
- The notebook JSON parsed and all Python cells compiled locally. Hosted Kaggle
  execution and a full real-data run were not performed.
- The [one-study trace](../../../src/trace_subject.py) uses shared preprocessing
  and optional saved predictions; it does not run model inference or require a GPU.
