"""Prepare paired studies from EchoNet metadata and videos."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..progress import progress

from .sources import (find_column, get_ef_label, locate_dataset_root, normalize_stem,
                      read_gray_frame, trace_polygon_mask, trace_rows_to_array)


def prepare_study(key, row, video_map, frame_groups, image_size, ef_col, edv_col, esv_col):
    """Run the same eligibility and frame selection for training and inspection."""
    if key not in video_map:
        return None, "video_missing"
    frame_groups = frame_groups
    if len(frame_groups) < 2:
        return None, "fewer_than_two_traced_frames"
    ef = get_ef_label(row, ef_col, edv_col, esv_col)
    if not np.isfinite(ef):
        return None, "missing_EF_label"

    cap = cv2.VideoCapture(str(video_map[key]))
    candidates = []
    try:
        for frame_index, trace_array in frame_groups:
            gray = read_gray_frame(cap, frame_index, image_size)
            if gray is None:
                continue
            orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            raw_mask = trace_polygon_mask(trace_array, orig_h, orig_w)
            if raw_mask is None:
                continue
            if raw_mask.shape != (image_size, image_size):
                raw_mask = cv2.resize(raw_mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
            area = int(raw_mask.sum())
            if area > 0:
                candidates.append((area, frame_index, gray, raw_mask, trace_array))
    finally:
        cap.release()

    if len(candidates) < 2:
        return None, "could_not_decode_two_annotated_frames"
    candidates.sort(key=lambda item: item[0])
    es = candidates[0]
    ed = candidates[-1]
    if ed[1] == es[1]:
        return None, "same_ED_ES_frame"

    return (ed, es, ef), None


def prepare_splits(config) -> Dict[str, dict]:
    """Read source files and build paired ED/ES images, masks, EF labels, and metadata."""
    data_root, filelist_path, traces_path = locate_dataset_root(config.data_root)
    print("Dataset location found:")
    print("  Dataset root      :", data_root)
    print("  FileList.csv      :", filelist_path)
    print("  VolumeTracings.csv:", traces_path)

    filelist_df = pd.read_csv(filelist_path)
    traces_df = pd.read_csv(traces_path)
    print("\nFileList.csv inspection")
    print("  Shape   :", filelist_df.shape)
    print("  Columns :", filelist_df.columns.tolist())
    if not config.validation_only:
        print(filelist_df.head(5).to_string(index=False))
    print("\nVolumeTracings.csv inspection")
    print("  Shape   :", traces_df.shape)
    print("  Columns :", traces_df.columns.tolist())
    if not config.validation_only:
        print(traces_df.head(8).to_string(index=False))

    file_col = find_column(filelist_df, ["FileName", "filename", "video", "video_name"])
    split_col = find_column(filelist_df, ["Split", "split"])
    ef_col = find_column(filelist_df, ["EF", "EjectionFraction", "Ejection_Fraction"], required=False)
    edv_col = find_column(filelist_df, ["EDV", "EndDiastolicVolume"], required=False)
    esv_col = find_column(filelist_df, ["ESV", "EndSystolicVolume"], required=False)
    regression = config.training_mode == "two_stage" and config.ef_method in ("direct", "both")
    if regression:
        if edv_col is None or esv_col is None:
            raise ValueError("direct and both require EDV and ESV in FileList.csv. Use --ef-method simpson for EF-only data.")
        for col in (edv_col, esv_col):
            filelist_df[col] = pd.to_numeric(filelist_df[col], errors="coerce")
    trace_file_col = find_column(traces_df, ["FileName", "filename"])
    trace_frame_col = find_column(traces_df, ["Frame", "frame"])
    trace_columns = {
        "x1": find_column(traces_df, ["X1", "x1"]),
        "y1": find_column(traces_df, ["Y1", "y1"]),
        "x2": find_column(traces_df, ["X2", "x2"]),
        "y2": find_column(traces_df, ["Y2", "y2"]),
    }
    print("\nColumn mapping confirmed:")
    print("  Study filename :", file_col)
    print("  Official split :", split_col)
    print("  EF label       :", ef_col)
    print("  EDV label      :", edv_col)
    print("  ESV label      :", esv_col)
    print("  Trace filename/frame and X1,Y1,X2,Y2 columns found.")

    split_aliases = {
        "TRAIN": "train", "TRAINING": "train",
        "VAL": "val", "VALID": "val", "VALIDATION": "val",
        "TEST": "test", "TESTING": "test",
    }
    filelist_df = filelist_df.copy()
    filelist_df["_key"] = filelist_df[file_col].astype(str).map(normalize_stem)
    filelist_df["_split"] = (
        filelist_df[split_col].astype(str).str.strip().str.upper().map(split_aliases)
    )
    split_counts = filelist_df.groupby("_key")["_split"].nunique()
    if (split_counts > 1).any():
        raise ValueError("A study ID appears in multiple official splits; split isolation cannot be guaranteed.")
    if config.validation_only:
        filelist_df = filelist_df[filelist_df["_split"].isin(["train", "val"])].copy()
        allowed_keys = set(filelist_df["_key"])
        traces_df = traces_df[traces_df[trace_file_col].astype(str).map(normalize_stem).isin(allowed_keys)].copy()
        print("Validation-only: test studies excluded from preparation and evaluation.")
    active_splits = ["train", "val"] if config.validation_only else ["train", "val", "test"]
    print("Original split values:", sorted(filelist_df[split_col].astype(str).str.strip().unique().tolist()))
    print("\nRows by recognized official split:")
    print(filelist_df["_split"].value_counts(dropna=False).to_string())
    unknown_splits = (
        filelist_df.loc[filelist_df["_split"].isna(), split_col].astype(str).unique().tolist()
    )
    if unknown_splits:
        print("\nWARNING: unrecognized split labels will be ignored:", unknown_splits)

    video_dir = data_root / "Videos"
    video_paths = sorted(
        path for path in video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".avi", ".mp4"}
        and (not config.validation_only or path.stem in allowed_keys)
    )
    video_map = {}
    for path in video_paths:
        if path.stem in video_map:
            raise ValueError(f"Duplicate video study ID {path.stem!r}: {video_map[path.stem]} and {path}")
        video_map[path.stem] = path
    print("Video directory:", video_dir)
    print(f"AVI/MP4 videos found: {len(video_paths):,}")
    for path in video_paths[:5]:
        print(path)
    if not video_paths:
        raise FileNotFoundError(f"No AVI or MP4 videos found in {video_dir}")

    traces_df = traces_df.copy()
    traces_df["_key"] = traces_df[trace_file_col].astype(str).map(normalize_stem)
    traces_df["_frame"] = pd.to_numeric(traces_df[trace_frame_col], errors="coerce")
    trace_frame_counts = traces_df.dropna(subset=["_frame"]).groupby("_key")["_frame"].nunique()
    print("\nTrace coverage summary:")
    print("  Unique studies with traces :", traces_df["_key"].nunique())
    print("  Studies with >=2 trace frames:", int((trace_frame_counts >= 2).sum()))
    print("  Studies with <2 trace frames :", int((trace_frame_counts < 2).sum()))

    inspect_key = next((
        key for key in filelist_df["_key"]
        if key in video_map and key in trace_frame_counts.index and trace_frame_counts.get(key, 0) >= 2
    ), None)
    if inspect_key is None:
        raise RuntimeError(
            "No study has both a video and at least two traced frames. "
            "Check file naming and the dataset structure."
        )
    inspect_path = video_map[inspect_key]
    cap = cv2.VideoCapture(str(inspect_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, inspect_frame = cap.read()
    cap.release()
    print("\nExample video inspection:")
    print("  File key  :", inspect_key)
    print("  Path      :", inspect_path)
    print(f"  Dimensions: {width} × {height}")
    print(f"  Frames    : {frame_count}")
    print(f"  FPS       : {fps:.2f}")
    print("  First frame read successfully:", bool(ret))
    print(
        "  Trace frames:",
        sorted(traces_df.loc[traces_df["_key"] == inspect_key, "_frame"].dropna().astype(int).unique().tolist()),
    )
    if ret and config.plots == "on" and config.max_plot_examples > 0:
        fig, ax = plt.subplots(figsize=(4, 4))
        if inspect_frame.ndim == 3:
            inspect_gray = cv2.cvtColor(inspect_frame, cv2.COLOR_BGR2GRAY)
        else:
            inspect_gray = inspect_frame
        ax.imshow(inspect_gray, cmap="gray")
        ax.set_title("Raw example video frame")
        ax.axis("off")
        fig.savefig(config.resolved_output_dir / "example_raw_video_frame.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    split_limits = {
        "train": config.train_limit,
        "val": config.val_limit,
        "test": config.test_limit,
    }
    selected_rows = {}
    for split_name in active_splits:
        split_rows = filelist_df[filelist_df["_split"] == split_name].copy()
        limit = split_limits[split_name]
        if limit is not None:
            if int(limit) < 0:
                raise ValueError(f"{split_name} limit must be >=0 or None, got {limit}")
            if int(limit) < len(split_rows):
                split_rows = split_rows.sample(n=int(limit), random_state=config.seed)
        selected_rows[split_name] = split_rows.reset_index(drop=True)
        print(
            f"{split_name.upper():5s}: selected {len(split_rows):,} / "
            f"{int((filelist_df['_split'] == split_name).sum()):,} official rows"
        )

    if any(len(selected_rows[name]) == 0 for name in active_splits):
        raise ValueError(
            "Each active split must contain at least one selected study. "
            "Set split limits appropriately."
        )

    trace_groups = defaultdict(list)
    for (key, frame), group in traces_df.dropna(subset=["_frame"]).groupby(
        ["_key", "_frame"], sort=False
    ):
        trace_groups[key].append((int(frame), trace_rows_to_array(group, trace_columns)))

    prepared = {
        split: {"images": [], "masks": [], "ef": [], "meta": []}
        for split in active_splits
    }
    skip_reasons = {name: defaultdict(int) for name in active_splits}

    for split_name in active_splits:
        rows = selected_rows[split_name]
        print(f"\nPreparing {split_name.upper()} split ({len(rows):,} requested studies)...")
        for row_idx, (_, row) in enumerate(progress(rows.iterrows(), config.progress, total=len(rows), desc=f"Prepare {split_name}", leave=False), start=1):
            key = row["_key"]
            if regression and not (np.isfinite(row[edv_col]) and row[edv_col] > 0
                                   and np.isfinite(row[esv_col]) and row[esv_col] >= 0):
                skip_reasons[split_name]["invalid_volume_labels"] += 1
                continue
            result, reason = prepare_study(key, row, video_map, trace_groups.get(key, []), config.image_size, ef_col, edv_col, esv_col)
            if reason:
                skip_reasons[split_name][reason] += 1
                continue
            ed, es, ef = result

            image_pair = np.stack([ed[2], es[2]], axis=0).astype(np.uint8)
            mask_pair = np.stack([ed[3], es[3]], axis=0).astype(np.uint8)
            prepared[split_name]["images"].append(image_pair)
            prepared[split_name]["masks"].append(mask_pair)
            prepared[split_name]["ef"].append(float(ef))
            long_axis_ed = (
                float(np.linalg.norm(ed[4][0, 2:4] - ed[4][0, 0:2])) if len(ed[4]) else np.nan
            )
            prepared[split_name]["meta"].append({
                "FileName": str(row[file_col]),
                "key": key,
                "split": split_name,
                "EF_clinical": float(ef),
                "ED_frame": int(ed[1]),
                "ES_frame": int(es[1]),
                "ED_mask_area_px": int(ed[0]),
                "ES_mask_area_px": int(es[0]),
                "long_axis_ED_px_from_trace": long_axis_ed,
            })
            if config.training_mode == "two_stage":
                meta = prepared[split_name]["meta"][-1]
                meta["video_path"] = str(video_map[key])
                if regression:
                    meta.update(EDV_clinical=float(row[edv_col]), ESV_clinical=float(row[esv_col]))
            if row_idx % 500 == 0 or row_idx == len(rows):
                print(
                    f"  Processed {row_idx:,}/{len(rows):,} rows | "
                    f"usable pairs so far: {len(prepared[split_name]['images']):,}"
                )

        print(
            f"  Completed {split_name.upper()}: "
            f"{len(prepared[split_name]['images']):,} paired studies ready"
        )

    print("\nPreprocessing summary by official split:")
    for split_name in active_splits:
        reasons = skip_reasons[split_name]
        if config.training_mode == "two_stage":
            prepared[split_name]["exclusions"] = dict(reasons)
        print(f"  {split_name}: selected={len(selected_rows[split_name])}, usable={len(prepared[split_name]['ef'])}, skipped={sum(reasons.values())}")
        for reason, count in sorted(reasons.items()):
            print(f"    {reason}: {count}")

    for split_name in active_splits:
        count = len(prepared[split_name]["images"])
        if count == 0:
            raise RuntimeError(f"No usable studies in {split_name}. Check annotations and video paths.")
        prepared[split_name]["images"] = np.stack(prepared[split_name]["images"])
        prepared[split_name]["masks"] = np.stack(prepared[split_name]["masks"])
        prepared[split_name]["ef"] = np.asarray(prepared[split_name]["ef"], dtype=np.float32)
        prepared[split_name]["meta"] = pd.DataFrame(prepared[split_name]["meta"])
        print(
            f"{split_name.upper():5s} arrays: "
            f"images={prepared[split_name]['images'].shape}, "
            f"masks={prepared[split_name]['masks'].shape}, "
            f"EF={prepared[split_name]['ef'].shape}"
        )

    print("\nFinal usable study totals (after missing-file/trace filtering):")
    for split_name in active_splits:
        print(f"  {split_name.upper():5s}: {len(prepared[split_name]['ef']):,}")
    return prepared


