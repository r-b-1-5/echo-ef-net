"""Construct a selected model with explicit, recorded source provenance."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
import torch
from .unet import LocalUNet


def build_model(device, image_size=112, repo_dir=None, architecture="local_unet"):
    if architecture == "local_unet":
        cls = LocalUNet
        provenance = {"architecture": architecture, "source": "src/models/unet.py", "revision": None, "sha256": hashlib.sha256(Path(__file__).with_name("unet.py").read_bytes()).hexdigest()}
    elif architecture == "milesial_unet":
        if repo_dir is None:
            raise ValueError("milesial_unet requires --model-repo pointing to a clean Git checkout")
        repo = Path(repo_dir).resolve()
        try:
            revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError("model repository must be a Git checkout") from exc
        if dirty:
            raise ValueError("model repository must be clean for reproducible provenance")
        if "unet" in sys.modules:
            raise RuntimeError("unet module already loaded; cannot verify its source")
        sys.path.insert(0, str(repo))
        try:
            from unet import UNet as cls
            if not Path(sys.modules["unet"].__file__).resolve().is_relative_to(repo):
                raise RuntimeError("imported U-Net is outside the selected repository")
        finally:
            sys.path.remove(str(repo))
        provenance = {"architecture": architecture, "source": str(repo), "revision": revision}
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    model = cls(n_channels=2, n_classes=4, bilinear=True).to(device)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 2, image_size, image_size, device=device))
    if tuple(output.shape) != (1, 4, image_size, image_size):
        raise RuntimeError(f"Unexpected model output shape: {tuple(output.shape)}")
    print("Model provenance:", provenance)
    return model, provenance
