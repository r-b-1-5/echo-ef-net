# DeepLabV3+ option — 2026-12-21

Added the local `deeplabv3_plus` model and notebook selection. The compact encoder, ASPP and decoder are described in [methodology](../../../methodology.md#network-input-and-output). The model starts from random weights; no external backbone or new dependency is required.

A CPU validation-only execution check used `python -m src.train` on synthetic videos at base revision `874fba9` with uncommitted changes, seed 42, 32-pixel inputs, batch size 1, one epoch and seven Simpson discs. It had 2 usable training and 2 validation studies, saved and restored the checkpoint, and wrote validation predictions and summary to `/workspace/scratch/deeplab-pilot/`. Global Dice was 0.4725 and mean per-frame Dice 0.2922; hard-mask EF was valid for 0/2 studies. These are artificial-data execution checks, not performance estimates. Kaggle, GPU and real-data runs remain unverified.

All 23 tests passed with `/workspace/echo-env/bin/python -m unittest discover -s tests`, including model forward/backward with a single image and odd dimensions, and notebook settings resolution.
