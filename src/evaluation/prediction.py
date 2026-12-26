"""Prediction and hard-mask Simpson volume estimation."""
from __future__ import annotations

import math
import numpy as np
import torch

from ..progress import progress

DIRECT_COLUMNS = ["EF_direct_pct", "EDV_direct", "ESV_direct"]


def simpson_volume_from_binary_mask(mask, n_discs=20):
    """Hard-mask single-view Simpson volume: (volume_px3, long_axis_px, disc widths)."""
    if n_discs <= 0:
        raise ValueError("n_discs must be positive")
    mask = np.asarray(mask).astype(bool)
    ys, xs = np.where(mask)
    if len(xs) < 30:
        return np.nan, np.nan, np.full(n_discs, np.nan)
    points = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    center = points.mean(axis=0)
    centered = points - center
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, np.argmax(eigenvalues)]
    minor = eigenvectors[:, np.argmin(eigenvalues)]
    s = centered @ major
    t = centered @ minor
    s_min, s_max = np.percentile(s, [1, 99])
    long_axis = float(s_max - s_min)
    if not np.isfinite(long_axis) or long_axis < 3:
        return np.nan, np.nan, np.full(n_discs, np.nan)

    edges = np.linspace(s_min, s_max, n_discs + 1)
    diameters = np.full(n_discs, np.nan, dtype=np.float64)
    for index in range(n_discs):
        in_disc = (s >= edges[index]) & (
            s < edges[index + 1] if index < n_discs - 1 else s <= edges[index + 1]
        )
        transverse = t[in_disc]
        if len(transverse) >= 3:
            q_low, q_high = np.percentile(transverse, [5, 95])
            diameters[index] = max(float(q_high - q_low), 0.0)

    valid = np.isfinite(diameters)
    if valid.sum() < min(n_discs, max(8, n_discs // 2)):
        return np.nan, long_axis, diameters
    # Interpolate occasional thin apical bins with neighboring valid measurements.
    indices = np.arange(n_discs)
    diameters[~valid] = np.interp(indices[~valid], indices[valid], diameters[valid])
    volume = (math.pi / 4.0) * (long_axis / n_discs) * np.square(diameters).sum()
    return float(volume), long_axis, diameters


@torch.no_grad()
def predict_split(model, loader, dataset_obj, device, n_discs=20, split_name="test", progress_mode="auto"):
    model.eval()
    all_images, all_masks, all_probs = [], [], []
    all_direct = []
    all_clinical_ef, all_soft_ef, all_soft_edv, all_soft_esv = [], [], [], []
    for images, masks, clinical_ef in progress(loader, progress_mode, desc=split_name.capitalize(), leave=False):
        images = images.to(device, dtype=torch.float32)
        output = model(images)
        if isinstance(output, tuple):
            output, direct = output
            all_direct.append(direct.cpu().numpy())
        logits = output.float()
        batch_size, _, height, width = logits.shape
        logits_pair = logits.view(batch_size, 2, 2, height, width)
        foreground = torch.softmax(logits_pair, dim=2)[:, :, 1]
        from ..training.objectives import soft_simpson_volume
        edv_soft = soft_simpson_volume(foreground[:, 0], n_discs=n_discs)
        esv_soft = soft_simpson_volume(foreground[:, 1], n_discs=n_discs)
        ef_soft = 100.0 * (edv_soft - esv_soft) / (edv_soft + 1e-6)

        all_images.append(images.cpu().numpy())
        all_masks.append(masks.numpy())
        all_probs.append(foreground.cpu().numpy())
        all_clinical_ef.extend(clinical_ef.numpy().tolist())
        all_soft_ef.extend(ef_soft.cpu().numpy().tolist())
        all_soft_edv.extend(edv_soft.cpu().numpy().tolist())
        all_soft_esv.extend(esv_soft.cpu().numpy().tolist())

    images_np = np.concatenate(all_images, axis=0)
    masks_np = np.concatenate(all_masks, axis=0)
    probs_np = np.concatenate(all_probs, axis=0)
    clinical_ef_np = np.asarray(all_clinical_ef, dtype=np.float32)
    soft_ef_np = np.asarray(all_soft_ef, dtype=np.float32)
    predicted_masks = (probs_np >= 0.5).astype(np.uint8)

    hard_edv, hard_esv, hard_ef, ed_lengths, es_lengths = [], [], [], [], []
    ed_widths_all, es_widths_all = [], []
    for index in range(len(predicted_masks)):
        v_ed, l_ed, w_ed = simpson_volume_from_binary_mask(
            predicted_masks[index, 0], n_discs=n_discs
        )
        v_es, l_es, w_es = simpson_volume_from_binary_mask(
            predicted_masks[index, 1], n_discs=n_discs
        )
        if np.isfinite(v_ed) and np.isfinite(v_es) and v_ed > 0:
            ef_hard = 100.0 * (v_ed - v_es) / v_ed
        else:
            ef_hard = np.nan
        hard_edv.append(v_ed)
        hard_esv.append(v_es)
        hard_ef.append(ef_hard)
        ed_lengths.append(l_ed)
        es_lengths.append(l_es)
        ed_widths_all.append(w_ed)
        es_widths_all.append(w_es)

    hard_ef_np = np.asarray(hard_ef, dtype=np.float32)
    # Keep invalid hard-mask EF values explicit; do not hide them in the availability count.
    return {
        **({"direct": np.concatenate(all_direct)} if all_direct else {}),
        "images": images_np,
        "masks_true": masks_np,
        "masks_pred": predicted_masks,
        "probs": probs_np,
        "clinical_ef": clinical_ef_np,
        "soft_ef": soft_ef_np,
        "soft_edv_px3": np.asarray(all_soft_edv),
        "soft_esv_px3": np.asarray(all_soft_esv),
        "hard_edv_px3": np.asarray(hard_edv),
        "hard_esv_px3": np.asarray(hard_esv),
        "hard_ef": hard_ef_np,
        "ed_lengths": np.asarray(ed_lengths),
        "es_lengths": np.asarray(es_lengths),
        "ed_widths": np.asarray(ed_widths_all),
        "es_widths": np.asarray(es_widths_all),
        "meta": dataset_obj.meta.copy(),
    }

