# Two-stage U-Net pilots — 2026-12-26

Added `two_stage` to `python -m src.train`. [Notebook 01](../../../notebooks/01_kaggle_training.ipynb) defaults to a bounded validation run with both outputs. The two local U-Nets train from scratch on the same annotated cohort. Video evaluation passes selected grayscale frames between them. See [methodology](../../../methodology.md#two-stage-video-pipeline) for the three output choices, units and first-pair rule. Corrected the shared EF fallback so volume-derived values of 0–1 percentage points are no longer multiplied by 100 twice.

## Synthetic CPU checks

Used the working tree based on `b8b15c3bdfc2b6941db1baff92f0e6ea0025cf24`, seed 42, PyTorch 2.15.0+cpu, AMP disabled. Generated small moving ellipses with `make_videos(root, (6, 2, 2))` in `tests/test_two_stage.py`. Split labels exercise routing. Patterns repeat across splits. There is no real dataset version or independent performance estimate.

Outputs and logs are under `echonet_results/two-stage-synthetic-2026-12-26/`. Each run used `configs/two_stage_kaggle_smoke.json`, its directory name as `--ef-method`, 32-pixel images, batch size 2, eight discs, progress off and one maximum plot example.

| Directory | Epochs per U-Net | Usable train / val / test | Video results |
|---|---:|---|---|
| `direct/` | 1 | 6 / 2 / excluded | No accepted validation pairs. Predictions stayed missing. Plots disabled. |
| `simpson/` | 1 | 6 / 2 / excluded | No accepted validation pairs. Predictions stayed missing. Plots disabled. |
| `both/` | 6 | 6 / 2 / 2 | Used `--no-validation-only` on the synthetic fixture. Both videos had two accepted pairs each. Direct and soft estimates were finite for both first pairs. Hard-mask EF was valid for 0/2. |

All three entry-point runs saved and restored both checkpoints and produced stage-specific and video-level tables. The joint run restored the first epoch of the paired model, which produced empty masks. Its first predicted pair was frames 2 and 6. The annotations were frames 10 and 14. Reloading both checkpoints and replaying one unlabeled video per mode reproduced the saved beat counts and available EF and direct volume predictions. The one-study trace in `trace/` matched the joint run's synthetic `TEST_0` row. Bounded overlays and area plots are under `both/examples/001/` and `replay-*/`.

All 60 tests passed with `python -m unittest discover -s tests -v` using the local dependency paths. The log is `suite-final.log` in the pilot directory. Deterministic model substitutes exercised valid hard-mask outputs, all three method choices and the missing-pair path. Notebook cells compiled and settings were exercised locally. Wrapper tests used simulated subprocesses and fixture outputs. Real EchoNet data, GPU training, hosted Kaggle execution, full experiments and scientific validation remain open.
