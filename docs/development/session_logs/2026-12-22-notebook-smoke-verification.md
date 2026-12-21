# Notebook smoke verification — 2026-12-22

Executed the code cells of `notebooks/01_kaggle_training.ipynb` locally against an isolated Git snapshot of the current working files (snapshot b59ace4fa385fda59a201ac9fb931dd1817e31ff). Substituted local paths and a synthetic video fixture for Kaggle inputs, disabled dependency installation, and used the existing checkout. The original repository was unchanged by the snapshot. The default smoke settings ran on CPU with seed 42, 112-pixel inputs, batch size 4, one epoch and 20 discs.

The wrapper completed, with 2/2 training and 2/2 validation studies usable. The best checkpoint was restored, validation predictions and both checkpoint files were written, and the notebook preview cells completed. The full run stayed disabled. Global Dice was 0.4431 and mean per-frame Dice was 0.4365. Hard-mask EF was finite for 2/2 synthetic studies. These values only confirm execution on artificial inputs.

Artifacts are in `echonet_results/notebook-e2e-pilot/smoke/`, including the run log, provenance, summary and plots. The pilot harness is in the same parent directory. Kaggle checkout, installation, GPU execution and the actual dataset layout remain unverified. The local environment emitted PyTorch AMP deprecation warnings.
