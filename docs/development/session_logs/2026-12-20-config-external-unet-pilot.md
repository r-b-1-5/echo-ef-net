# Config profiles and external U-Net pilot — 2026-12-20

- Exposed the supported run settings in editable JSON profiles for bounded
  Kaggle and full local/Kaggle runs. The shared entry point and defaults remain
  in `src.train` and `src.config`; CLI options override the profile. The Kaggle
  notebook selects profiles and supplies environment-specific paths. Its
  wrapper enforces validation-only for smoke and test evaluation for full;
  other profile limits remain in effect. See the [README](../../../README.md).
- Tested the actual clean Milesial/Pytorch-UNet checkout at revision
  `21d7850f2af30a9695bbeea75f3136aa538cfc4a`, cloned under ignored
  `echonet_results/external-Pytorch-UNet`. The project base revision was
  `57c52bcea4dc9bc1eceab12c4910f7aa253b7fa8` with uncommitted changes. The
  generated synthetic input videos were from
  `echonet_results/structure-review-pilot/data`; these are not patient data.
- The shared entry point ran on CPU, PyTorch 2.15.0+cpu, seed 42, image size 32,
  batch size 2, one epoch, seven Simpson discs and AMP disabled. It used
  `python -m src.train --data-root echonet_results/structure-review-pilot/data
  --output-dir echonet_results/external-unet-pilot --architecture milesial_unet
  --model-repo echonet_results/external-Pytorch-UNet --image-size 32 --epochs 1
  --batch-size 2 --simpson-discs 7 --disable-amp --progress off --plots off`.
  A locally installed `tqdm` was made available through `PYTHONPATH`.
- Usable train/validation/test counts were 2/2/2; the best checkpoint was saved
  and restored, and test predictions and a summary were written under
  `echonet_results/external-unet-pilot`. Global test Dice/IoU were
  0.4402/0.2822; per-frame Dice was 0.4336 ± 0.1014 and IoU 0.2822 ± 0.0830.
  Hard-mask EF was valid for 2/2. These synthetic numbers are execution checks,
  not estimates of model performance.
- Repeated the external-model run with `--config configs/kaggle_smoke.json`
  and CLI overrides for the synthetic paths, architecture, model checkout,
  image size 32, batch size 2, seven discs, disabled AMP, progress and plots.
  It produced `echonet_results/config-external-pilot` with 2/2 usable
  train/validation studies, a restored checkpoint and validation predictions;
  the test split was untouched. Validation global Dice/IoU were 0.4402/0.2822,
  per-frame Dice/IoU 0.4336 ± 0.1014/0.2822 ± 0.0830, and hard-mask EF was
  valid for 2/2. Validation selected the checkpoint and is not held out.
- The default Python environment lacks `tqdm`, which is declared in
  `requirements.txt`; install the requirements for normal use. PyTorch emitted
  deprecation warnings for `torch.cuda.amp` APIs. Real patient data, the hosted
  Kaggle runtime, CUDA, and a full experiment remain unverified.
- With the local `tqdm` on `PYTHONPATH`, `python -m unittest discover -s tests`
  passed 16 tests. Kaggle notebook Python cells compiled and `git diff --check`
  reported no whitespace errors.
