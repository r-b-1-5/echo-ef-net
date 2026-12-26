"""A paired local U-Net with a direct EF, EDV and ESV readout."""

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from .unet import LocalUNet


class PairedRegressionUNet(LocalUNet):
    """Pool three decoder maps, optionally sharing the decoder with ED/ES masks."""

    def __init__(self, ef_method):
        if ef_method not in ("direct", "both"):
            raise ValueError("Paired regression requires direct or both")
        super().__init__(n_channels=2, n_classes=7 if ef_method == "both" else 3)
        self.ef_method = ef_method

    def forward(self, x):
        maps = super().forward(x)
        logits = maps[:, :4].contiguous() if self.ef_method == "both" else None
        scores = maps[:, -3:].float().mean(dim=(2, 3))
        # EF is unconstrained. Volumes are positive, with no forced ordering.
        direct = 100.0 * torch.cat((scores[:, :1], F.softplus(scores[:, 1:])), dim=1)
        return logits, direct


def build_regression_model(device, ef_method):
    model = PairedRegressionUNet(ef_method).to(device)
    source = Path(__file__)
    # Use a canonical newline sequence across Windows and Kaggle checkouts.
    def digest(path):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    provenance = {
        "architecture": "local_unet", "contract": "paired_regression", "ef_method": ef_method,
        "source": "src/models/paired_regression.py",
        "sha256": digest(source),
        "backbone_sha256": digest(source.with_name("unet.py")),
        "targets": ["EF_pct", "EDV", "ESV"], "volume_units": "FileList.csv",
    }
    return model, provenance
