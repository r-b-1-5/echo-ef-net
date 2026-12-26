"""Checkpoint restoration and batched, independent-frame video inference."""
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch

from .models.loader import build_model
from .progress import progress
from .training.single_frame import build_single_frame_model


class VideoDecodeError(ValueError):
    """A video could not be read, independently of model or configuration errors."""


def _provenance_matches(recorded, actual):
    """Accept legacy source hashes differing only in LF versus CRLF checkout."""
    if not isinstance(recorded, dict):
        return False
    if {k: v for k, v in recorded.items() if k != 'sha256'} != {k: v for k, v in actual.items() if k != 'sha256'}:
        # External model paths can differ between training and inference.
        if actual.get('architecture') != 'milesial_unet' or any(recorded.get(k) != actual.get(k) for k in ('architecture', 'revision')):
            return False
    expected = recorded.get('sha256')
    if expected == actual.get('sha256'):
        return True
    source = actual.get('source', '')
    if source not in ('src/models/unet.py', 'src/models/unet_plus_plus.py', 'src/models/deeplabv3_plus.py'):
        return False
    data = (Path(__file__).resolve().parents[1] / source).read_bytes().replace(b'\r\n', b'\n')
    return expected in {hashlib.sha256(data).hexdigest(), hashlib.sha256(data.replace(b'\n', b'\r\n')).hexdigest()}


def load_single_frame_checkpoint(path, device):
    """Restore the trained single-frame model and its recorded grid size."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    size = checkpoint.get("image_size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("single-frame checkpoint must record a positive image size")
    model, provenance = build_single_frame_model(device, size)
    if not _provenance_matches(checkpoint.get("model_provenance"), provenance):
        raise ValueError("single-frame checkpoint model provenance does not match")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint, size


def load_paired_checkpoint(path, device, image_size, model_repo=None):
    """Restore a paired checkpoint; old paired checkpoints do not record grid size."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    provenance = checkpoint.get("model_provenance")
    if not isinstance(provenance, dict) or not provenance.get("architecture") or provenance.get("contract") in ("single_frame", "paired_regression"):
        raise ValueError("a compatible paired checkpoint with model provenance is required")
    recorded_size = checkpoint.get("image_size")
    if recorded_size is not None and (not isinstance(recorded_size, int) or isinstance(recorded_size, bool) or recorded_size <= 0):
        raise ValueError("paired checkpoint image size must be a positive integer")
    if recorded_size is not None and recorded_size != image_size:
        raise ValueError("paired checkpoint image size does not match video grid")
    model, actual = build_model(device, image_size=image_size, architecture=provenance["architecture"], repo_dir=model_repo)
    if not _provenance_matches(provenance, actual):
        raise ValueError("paired checkpoint model provenance does not match selected source")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def predict_pair(model, ed_image, es_image, device):
    """Return paired foreground masks and probabilities, in ED, ES order."""
    masks, probabilities, _ = predict_pair_outputs(model, ed_image, es_image, device, "simpson")
    if not np.isfinite(probabilities).all():
        raise ValueError("paired model produced non-finite probabilities")
    return masks, probabilities


@torch.no_grad()
def predict_pair_outputs(model, ed_image, es_image, device, ef_method):
    """One paired forward pass. Keep direct and Simpson validity independent."""
    images = np.asarray([ed_image, es_image])
    if images.ndim != 3 or images.shape[1] != images.shape[2]:
        raise ValueError("paired images must have matching square shapes")
    x = torch.as_tensor(images, device=device, dtype=torch.float32)[None] / 255.0
    outputs = model(x)
    direct = None
    if ef_method == "simpson":
        logits = outputs
    else:
        logits, values = outputs
        if values.shape != (1, 3):
            raise ValueError("expected one EF, EDV and ESV triple")
        direct = values[0].float().cpu().numpy()
        if ef_method == "direct":
            return None, None, direct
    if tuple(logits.shape) != (1, 4, *images.shape[1:]):
        raise ValueError("paired model must output four logits on the input grid")
    probabilities = logits.float().reshape(1, 2, 2, *images.shape[1:]).softmax(2)[0, :, 1].cpu().numpy()
    if not np.isfinite(probabilities).all():
        return np.full_like(probabilities, np.nan), probabilities, direct
    return probabilities >= 0.5, probabilities, direct


def infer_video(path, model, device, image_size, batch_size=16, max_frames=None, progress_mode="auto"):
    """Decode a video prefix and infer each readable frame without annotation inputs.

    A decode failure ends the prefix; it is never silently bridged. Invalid FPS is
    returned as None, so callers can reject time-based selection explicitly.
    """
    if image_size <= 0 or batch_size <= 0 or (max_frames is not None and max_frames <= 0):
        raise ValueError("image_size, batch_size and max_frames must be positive")
    cap = cv2.VideoCapture(str(Path(path)))
    if not cap.isOpened():
        cap.release()
        raise VideoDecodeError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = fps if np.isfinite(fps) and fps > 0 else None
        count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = int(count) if np.isfinite(count) and count > 0 else None
        frames = []
        while max_frames is None or len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim != 2:
                raise VideoDecodeError(f"Invalid frame at index {len(frames)}")
            if frame.shape != (image_size, image_size):
                frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
            frames.append(frame.astype(np.uint8))
    finally:
        cap.release()
    if not frames:
        raise VideoDecodeError("Video contains no decodable frames")
    frames = np.stack(frames)
    probabilities = []
    model.eval()
    with torch.no_grad():
        for start in progress(range(0, len(frames), batch_size), progress_mode, desc="Infer video frames"):
            batch = torch.as_tensor(frames[start:start + batch_size], device=device, dtype=torch.float32)[:, None] / 255.0
            logits = model(batch).float()
            if tuple(logits.shape) != (len(batch), 2, image_size, image_size):
                raise ValueError("single-frame model must output two logits on the input grid")
            probabilities.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
    probabilities = np.concatenate(probabilities)
    # Non-finite frames are exposed rather than interpreted as empty masks.
    valid = np.isfinite(probabilities).all(axis=(1, 2))
    masks = probabilities >= 0.5
    areas = masks.sum(axis=(1, 2)).astype(float)
    areas[~valid] = np.nan
    return {"frames": frames, "masks": masks, "probabilities": probabilities,
            "indices": np.arange(len(frames)), "areas": areas, "valid": valid,
            "fps": fps, "reported_frame_count": count,
            "stopped_at_frame_limit": max_frames is not None and len(frames) == max_frames}
