"""Construct a selected model with explicit, recorded source provenance."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import subprocess
import sys
from pathlib import Path
import torch
from .unet import LocalUNet


def build_model(device, image_size=112, repo_dir=None, architecture="local_unet"):
    model = None
    if architecture == "deeplabv3_plus":
        from .deeplabv3_plus import DeepLabV3Plus
        model = DeepLabV3Plus()
        path = Path(__file__).with_name("deeplabv3_plus.py")
        provenance = {"architecture": architecture, "source": "src/models/deeplabv3_plus.py", "revision": None, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    elif architecture == "unet_plus_plus":
        from .unet_plus_plus import UNetPlusPlus
        model = UNetPlusPlus()
        path = Path(__file__).with_name("unet_plus_plus.py")
        provenance = {"architecture": architecture, "source": "src/models/unet_plus_plus.py", "revision": None, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    elif architecture == "nnunet_2d":
        if image_size % 8:
            raise ValueError("nnunet_2d requires image_size divisible by 8")
        try:
            from dynamic_network_architectures.architectures.unet import PlainConvUNet
        except ImportError as exc:
            raise ImportError("nnunet_2d requires dynamic-network-architectures; install project requirements") from exc
        model = PlainConvUNet(2, 4, (32, 64, 128, 256), torch.nn.Conv2d, 3,
                              (1, 2, 2, 2), 2, 4, 2, conv_bias=True,
                              norm_op=torch.nn.InstanceNorm2d, norm_op_kwargs={"eps": 1e-5, "affine": True},
                              nonlin=torch.nn.LeakyReLU, nonlin_kwargs={"inplace": True}, deep_supervision=False)
        provenance = {"architecture": architecture, "source": "dynamic-network-architectures:PlainConvUNet", "revision": version("dynamic-network-architectures")}
    elif architecture == "local_unet":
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
    if model is None:
        model = cls(n_channels=2, n_classes=4, bilinear=True)
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 2, image_size, image_size, device=device))
    if tuple(output.shape) != (1, 4, image_size, image_size):
        raise RuntimeError(f"Unexpected model output shape: {tuple(output.shape)}")
    print("Model provenance:", provenance)
    return model, provenance
