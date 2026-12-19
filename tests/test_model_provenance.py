import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from src.models import build_model
from src.training import restore_best_checkpoint


class ModelProvenanceTests(unittest.TestCase):
    def test_selection_and_restore_provenance(self):
        model, source = build_model(torch.device("cpu"), image_size=32)
        self.assertEqual(source["architecture"], "local_unet")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            torch.save({"model_provenance": source, "model_state_dict": model.state_dict(),
                        "epoch": 1, "best_val_total": 1.0}, checkpoint)
            restore_best_checkpoint(model, checkpoint, "cpu", source)
            with self.assertRaisesRegex(ValueError, "provenance"):
                restore_best_checkpoint(model, checkpoint, "cpu", {**source, "architecture": "other"})
        with self.assertRaises(ValueError):
            build_model(torch.device("cpu"), architecture="invalid")
        with self.assertRaises(ValueError):
            build_model(torch.device("cpu"), architecture="milesial_unet")

    def test_upstream_clean_checkout_and_dirty_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "unet.py").write_text(
                "import torch\nclass UNet(torch.nn.Module):\n"
                "    def __init__(self, n_channels, n_classes, bilinear):\n"
                "        super().__init__(); self.conv = torch.nn.Conv2d(n_channels, n_classes, 1)\n"
                "    def forward(self, x): return self.conv(x)\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "unet.py"], check=True)
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture"], check=True)
            revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            code = ("import sys, torch; from src.models import build_model; "
                    "m, p = build_model(torch.device('cpu'), image_size=32, "
                    "architecture='milesial_unet', repo_dir=sys.argv[1]); "
                    "assert p['revision'] == sys.argv[2]; assert p['source'] == sys.argv[1]")
            subprocess.run([sys.executable, "-c", code, str(repo.resolve()), revision], check=True)
            (repo / "unet.py").write_text("# modified\n", encoding="utf-8")
            result = subprocess.run([sys.executable, "-c", code, str(repo.resolve()), revision], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must be clean", result.stderr)
