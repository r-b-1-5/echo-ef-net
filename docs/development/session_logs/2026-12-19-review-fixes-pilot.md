# Review fixes and bounded synthetic pilot — 2026-12-19

- Addressed the [structure review](2026-12-19-structure-review-pilot.md):
  explicit local or supplied-checkout U-Net selection, model-aware checkpoint
  names and provenance, matching provenance on restore, the small-disc hard-mask
  bug, and configurable diagnostic labels. The local model is now the default;
  the supplied upstream checkout must be clean and is not cloned automatically.
  The disc validity rule and the selection contract are in [methodology](../../../methodology.md).
- Added model selection and provenance, ED/ES alignment, disc-count and soft
  objective numerical regression tests. Fixed numerical references detect drift;
  they do not independently establish scientific validity. `python -m unittest
  discover -s tests -v` passed all 10 tests. External selection was tested with
  a temporary fixture checkout, not the actual upstream implementation.
- Pilot: reused six generated 32 × 32 videos from
  `echonet_results/structure-review-pilot/data`, two in each synthetic split;
  no patient data. Base Git revision `ca860cc4cf6cdbc712ee24c17ce91f2422f4cb60`
  with uncommitted changes. CPU, PyTorch 2.15.0+cpu, seed 42, local U-Net,
  one epoch, batch size 2, seven discs, AMP disabled. Command:

  `python -m src.train --data-root echonet_results/structure-review-pilot/data --output-dir echonet_results/review-fixes-pilot --architecture local_unet --image-size 32 --epochs 1 --batch-size 2 --simpson-discs 7 --disable-amp`

- Usable train/validation/test counts 2/2/2. Best checkpoint saved and restored
  at epoch 1; metadata records local model source SHA-256
  `235650a217da63134b33acd185e191488dfd14365ca988ba37e569c9a13be755`.
  Synthetic test global Dice/IoU were 0.4402/0.2822; mean per-frame Dice was
  0.4336 ± 0.1014 and IoU 0.2822 ± 0.0830. Hard-mask EF was valid for 2/2.
  These synthetic figures are execution checks, not performance estimates.
- Artifacts and predictions are under ignored `echonet_results/review-fixes-pilot/`;
  console log is `echonet_results/review-fixes-pilot.log`. No real-data or
  hosted Kaggle run was performed. The supplied upstream implementation still
  needs a pilot using the actual selected checkout.
