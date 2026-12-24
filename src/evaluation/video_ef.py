"""Pair and study-level EF summaries for the experimental video workflow."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)

from .prediction import simpson_volume_from_binary_mask
from .reporting import volume_order_counts
from ..training.objectives import soft_simpson_volume


def evaluate_pair(masks, probabilities, n_discs=20, soft=True):
    """Estimate relative volumes for ED/ES arrays; preserve unavailable estimates."""
    masks = np.asarray(masks)
    if masks.ndim != 3 or masks.shape[0] != 2:
        raise ValueError("masks must have shape (2, height, width)")
    if n_discs <= 0:
        raise ValueError("n_discs must be positive")
    if not np.isfinite(masks).all():
        hard = [np.nan, np.nan]
    else:
        hard = [simpson_volume_from_binary_mask(mask, n_discs)[0] for mask in masks]
    ed, es = hard
    valid = np.isfinite(ed) and np.isfinite(es) and ed > 0
    result = {"hard_edv_px3": ed, "hard_esv_px3": es,
              "hard_ef": 100.0 * (ed - es) / ed if valid else np.nan,
              "failure_reason": "" if valid else "unavailable or non-positive ED volume or unavailable ES volume",
              "soft_edv_px3": np.nan, "soft_esv_px3": np.nan, "soft_ef": np.nan,
              "soft_failure_reason": "disabled" if not soft else ""}
    if soft:
        probabilities = np.asarray(probabilities, dtype=np.float32)
        if probabilities.shape != masks.shape:
            raise ValueError("probabilities must match masks shape")
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
            result["soft_failure_reason"] = "non-finite or out-of-range probabilities"
        else:
            with torch.no_grad():
                volumes = soft_simpson_volume(torch.from_numpy(probabilities), n_discs=n_discs).numpy()
            sed, ses = map(float, volumes)
            result.update(soft_edv_px3=sed, soft_esv_px3=ses)
            if np.isfinite(sed) and np.isfinite(ses) and sed > 0:
                result["soft_ef"] = 100.0 * (sed - ses) / (sed + 1e-6)
            else:
                result["soft_failure_reason"] = "unavailable or non-positive soft ED volume or unavailable ES volume"
    return result


def summarize_study(pairs):
    """Summarize chronological accepted pairs, falling back to the first valid EF.

    Soft averages use exactly the hard-valid pairs. A nonfinite soft estimate
    makes that flow unavailable, rather than silently changing its contributors.
    """
    valid = [i for i, pair in enumerate(pairs) if np.isfinite(pair["hard_ef"])]
    result = {"accepted_pairs": len(pairs), "valid_pairs": len(valid),
              "invalid_pair_indices": [i for i in range(len(pairs)) if i not in valid],
              "first_valid_pair_index": valid[0] if valid else None,
              "first_hard_ef": np.nan, "mean_hard_ef": np.nan,
              "first_soft_ef": np.nan, "mean_soft_ef": np.nan,
              "soft_valid_pairs": 0}
    if valid:
        result["first_hard_ef"] = float(pairs[valid[0]]["hard_ef"])
        result["mean_hard_ef"] = float(np.mean([pairs[i]["hard_ef"] for i in valid]))
        soft = np.asarray([pairs[i].get("soft_ef", np.nan) for i in valid], dtype=float)
        result["soft_valid_pairs"] = int(np.isfinite(soft).sum())
        if np.isfinite(soft[0]):
            result["first_soft_ef"] = float(np.clip(soft[0], 0, 100))
        if np.isfinite(soft).all():
            result["mean_soft_ef"] = float(np.clip(np.mean(soft), 0, 100))
    return result


def _metrics(clinical, predicted, threshold):
    if len(clinical) == 0:
        return {key: None for key in ("mae", "rmse", "r2", "accuracy", "precision", "recall", "f1", "roc_auc")}
    actual = clinical < threshold
    classified = predicted < threshold
    return {"mae": float(mean_absolute_error(clinical, predicted)),
            "rmse": float(mean_squared_error(clinical, predicted) ** .5),
            "r2": float(r2_score(clinical, predicted)) if len(clinical) > 1 and np.ptp(clinical) > 0 else None,
            "accuracy": float(accuracy_score(actual, classified)),
            "precision": float(precision_score(actual, classified, zero_division=0)),
            "recall": float(recall_score(actual, classified, zero_division=0)),
            "f1": float(f1_score(actual, classified, zero_division=0)),
            "roc_auc": float(roc_auc_score(actual, threshold - predicted)) if np.unique(actual).size == 2 else None}


def summarize_cohort(studies, pairs, threshold=50, soft=True):
    """Compare flows on matched labeled studies and report separate coverage.

    Each study contains clinical_ef and the keys returned by summarize_study.
    Each item in pairs is one accepted, evaluated pair across the cohort.
    """
    clinical = np.asarray([row.get("clinical_ef", np.nan) for row in studies], dtype=float)
    first = np.asarray([row["first_hard_ef"] for row in studies], dtype=float)
    mean = np.asarray([row["mean_hard_ef"] for row in studies], dtype=float)
    label_valid = np.isfinite(clinical)
    first_valid, mean_valid = np.isfinite(first), np.isfinite(mean)
    matched = label_valid & first_valid & mean_valid
    result = {"studies": len(studies), "labeled_studies": int(label_valid.sum()),
              "first_coverage": int(first_valid.sum()), "mean_coverage": int(mean_valid.sum()),
              "first_labeled_valid": int((first_valid & label_valid).sum()),
              "mean_labeled_valid": int((mean_valid & label_valid).sum()),
              "matched_labeled_studies": int(matched.sum()), "threshold": threshold,
              "first": _metrics(clinical[matched], first[matched], threshold),
              "mean": _metrics(clinical[matched], mean[matched], threshold),
              "volume_diagnostics": {}}
    for kind in ("hard", "soft"):
        result["volume_diagnostics"][kind] = volume_order_counts(
            [row.get(f"{kind}_edv_px3", np.nan) for row in pairs],
            [row.get(f"{kind}_esv_px3", np.nan) for row in pairs])
    if soft:
        result["soft"] = {}
        for flow in ("first", "mean"):
            values = np.asarray([row.get(f"{flow}_soft_ef", np.nan) for row in studies], dtype=float)
            eligible = matched & np.isfinite(values)
            result["soft"][flow] = {"valid_labeled_studies": int(eligible.sum()),
                                    "nonfinite_matched_studies": int((matched & ~np.isfinite(values)).sum()),
                                    "mae": float(mean_absolute_error(clinical[eligible], values[eligible])) if eligible.any() and eligible.sum() == matched.sum() else None}
    return result
