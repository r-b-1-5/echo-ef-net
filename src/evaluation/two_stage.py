"""Evaluate predicted video phases separately from annotated-pair diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..beat_selection import select_beats
from ..progress import progress
from ..video_inference import (VideoDecodeError, infer_video, load_paired_checkpoint,
                               load_single_frame_checkpoint, predict_pair_outputs)
from .video_plots import save_video_review
from .prediction import DIRECT_COLUMNS as DIRECT
from .reporting import volume_order_counts
from .video_ef import evaluate_pair


SIMPSON = ["hard_ef", "hard_edv_px3", "hard_esv_px3", "soft_ef", "soft_edv_px3", "soft_esv_px3"]


def load_pipeline(directory, device):
    """Reload a trusted two-stage run for predict_video, without training data."""
    from ..config import RunConfig
    from ..models.paired_regression import build_regression_model
    from ..training.engine import restore_best_checkpoint

    directory = Path(directory)
    summary = json.loads((directory / "run_summary.txt").read_text(encoding="utf-8"))
    config = RunConfig(**summary["config"])
    if config.training_mode != "two_stage":
        raise ValueError("Expected a two-stage run")
    selector_path, paired_path = (directory / name for name in summary["checkpoints"])
    selector, checkpoint, size = load_single_frame_checkpoint(selector_path, device)
    del checkpoint
    if size != config.image_size:
        raise ValueError("Selector image size does not match run settings")
    if config.ef_method == "simpson":
        paired, checkpoint = load_paired_checkpoint(paired_path, device, size)
    else:
        paired, provenance = build_regression_model(device, config.ef_method)
        checkpoint = restore_best_checkpoint(paired, paired_path, device, provenance)
    if checkpoint.get("image_size") != size:
        raise ValueError("Paired image size does not match selector")
    return selector, paired, config


def predict_video(path, selector, paired, device, config, *, example_dir=None, reference=None):
    """Predict every accepted beat. Optional references are used only to draw overlays."""
    video = infer_video(path, selector, device, config.image_size, config.batch_size,
                        config.max_video_frames, progress_mode="off")
    selection = select_beats(video["indices"], video["areas"], video["fps"], config.beat_settings)
    paired.eval()
    beats = []
    first_masks = []
    for pair in selection["pairs"]:
        ed, es = pair["ed_frame"], pair["es_frame"]
        masks, probabilities, direct = predict_pair_outputs(
            paired, video["frames"][ed], video["frames"][es], device, config.ef_method
        )
        row = dict(pair)
        if direct is not None:
            row.update(zip(DIRECT, direct))
            row["direct_failure_reason"] = "" if np.isfinite(direct).all() else "nonfinite_direct_output"
        if masks is not None:
            row.update(evaluate_pair(masks, probabilities, config.simpson_discs, soft=True))
        if not beats and example_dir is not None:
            first_masks.append(video["masks"][[ed, es]] if masks is None else np.nan_to_num(masks))
        beats.append(row)

    info = {"frames_decoded": len(video["frames"]), "fps": video["fps"],
            "reported_frame_count": video["reported_frame_count"],
            "stopped_at_frame_limit": video["stopped_at_frame_limit"],
            "accepted_pairs": len(beats), "selection_flags": " | ".join(selection["flags"]),
            "selection_failure": "" if beats else ("invalid_frame_rate" if not video["fps"] else "no_accepted_pair")}
    if example_dir is not None:
        example_dir.mkdir(parents=True, exist_ok=True)
        save_video_review(example_dir, video, selection, beats[:1], reference or {}, False, first_masks, True,
                          mask_source="Selector" if config.ef_method == "direct" else "EF model")
    return info, beats


def _mae(values):
    values = np.asarray(values, dtype=float)
    return float(np.abs(values).mean()) if len(values) else None


def _summarize(table, method):
    selected = table.selection_available
    summary = {"studies": len(table), "with_predicted_pair": int((table.accepted_pairs > 0).sum()),
               "with_selected_estimate": int(selected.sum()),
               "selection_failures": table.loc[~selected, "estimate_selection_failure"].value_counts().to_dict(),
               "nearest_phase": {}}
    for phase in ("ED", "ES"):
        errors = table[f"{phase}_nearest_error_frames"].dropna()
        summary["nearest_phase"][phase] = {
            "reference_in_prefix": int(table[f"{phase}_reference_in_prefix"].sum()),
            "matched": len(errors), "mae_frames": _mae(errors),
        }
    if method != "simpson":
        from ..training.paired_regression import direct_metrics
        targets = table[["EF_clinical", "EDV_clinical", "ESV_clinical"]].to_numpy()
        summary["direct"] = direct_metrics(targets, table[DIRECT].to_numpy())
    if method != "direct":
        for kind in ("hard", "soft"):
            ef = table[f"{kind}_ef"]
            valid = np.isfinite(ef)
            predicted = ef if kind == "hard" else ef.clip(0, 100)
            mae = _mae(predicted[valid] - table.EF_clinical[valid])
            summary[kind] = {
                "valid": int(valid.sum()),
                "ef_mae_pp": None if kind == "soft" and (selected & ~valid).any() else mae,
                "volume_diagnostics": volume_order_counts(table[f"{kind}_edv_px3"], table[f"{kind}_esv_px3"]),
            }
    if method == "both":
        matched = np.isfinite(table.hard_ef) & np.isfinite(table[DIRECT]).all(axis=1)
        summary["matched"] = {
            "studies": int(matched.sum()),
            "hard_ef_mae_pp": _mae((table.hard_ef - table.EF_clinical)[matched]),
            "direct_ef_mae_pp": _mae((table.EF_direct_pct - table.EF_clinical)[matched]),
        }
    return summary


def evaluate_videos(split, selector, paired, device, config):
    """Keep one row per prepared study, including failed decodes and missed beats."""
    output = config.resolved_output_dir
    columns = []
    if config.ef_method != "direct":
        columns.extend([*SIMPSON, "failure_reason", "soft_failure_reason"])
    if config.ef_method != "simpson":
        columns.extend([*DIRECT, "direct_failure_reason"])
    studies, all_beats = [], []
    meta = split["meta"]
    for i, row in enumerate(progress(meta.to_dict("records"), config.progress, desc="Evaluate videos")):
        example = reference = None
        if config.plots == "on" and i < config.max_plot_examples:
            example = output / "examples" / f"{i + 1:03d}"
            reference = {row[f"{phase}_frame"]: split["masks"][i, p] for p, phase in enumerate(("ED", "ES"))}
            row["example_dir"] = str(example.relative_to(output))
        try:
            info, beats = predict_video(row["video_path"], selector, paired, device, config,
                                        example_dir=example, reference=reference)
        except VideoDecodeError as exc:
            row.pop("example_dir", None)
            info = {"frames_decoded": 0, "accepted_pairs": 0, "selection_failure": str(exc)}
            beats = []
        row.update(info)
        first = beats[0] if beats else {}
        references_available = all(0 <= row[f"{phase}_frame"] < info["frames_decoded"]
                                   for phase in ("ED", "ES"))
        # Choose a coherent accepted pair; ties retain chronological order.
        closest_index = min(range(len(beats)), key=lambda j: (
            abs(beats[j]["ed_frame"] - row["ED_frame"]) +
            abs(beats[j]["es_frame"] - row["ES_frame"])), default=None) if references_available else None
        closest = beats[closest_index] if closest_index is not None else {}
        numeric_columns = [key for key in columns if not key.endswith("failure_reason")]
        mean = {}
        for key in numeric_columns:
            values = np.asarray([beat.get(key, np.nan) for beat in beats], dtype=float)
            # Require all accepted pairs to contribute, making missing estimates visible.
            mean[key] = float(values.mean()) if len(values) and np.isfinite(values).all() else np.nan
        for name, pair in (("first", first), ("closest", closest), ("mean", mean)):
            for key in numeric_columns:
                row[f"{name}_{key}"] = pair.get(key, np.nan)
            if name != "mean":
                for phase in ("ED", "ES"):
                    row[f"{name}_{phase}_frame"] = pair.get(phase.lower() + "_frame")
        row["closest_pair_index"] = closest_index
        row["video_pair_selection"] = config.video_pair_selection
        choice = {"first": first, "closest": closest, "mean": mean}[config.video_pair_selection]
        row["selection_available"] = bool(beats) and (config.video_pair_selection != "closest" or bool(closest))
        row["estimate_selection_failure"] = ("" if row["selection_available"] else
            "no_accepted_pair" if not beats else "reference_frames_outside_decoded_video")
        for key in columns:
            row[key] = choice.get(key, np.nan)
        for phase in ("ED", "ES"):
            target = row[f"{phase}_frame"]
            key = phase.lower() + "_frame"
            row[f"predicted_{phase}_frame"] = choice.get(key)
            in_prefix = 0 <= target < info["frames_decoded"]
            row[f"{phase}_reference_in_prefix"] = in_prefix
            errors = [pair[key] - target for pair in beats] if in_prefix else []
            row[f"{phase}_nearest_error_frames"] = min(errors, key=abs, default=None)
        studies.append(row)
        all_beats.extend({"key": row["key"], "pair_index": j,
                          "is_first": j == 0, "is_closest": j == closest_index, **beat}
                         for j, beat in enumerate(beats))

    label = "validation" if config.validation_only else "test"
    table = pd.DataFrame(studies)
    table.to_csv(output / f"{label}_predictions.csv", index=False)
    beat_columns = ["key", "pair_index", "is_first", "is_closest", "ed_frame", "es_frame", "ed_area", "es_area", "ed_es_seconds", "ambiguous", *columns]
    pd.DataFrame(all_beats, columns=beat_columns).to_csv(output / "all_beats.csv", index=False)
    return _summarize(table, config.ef_method)
