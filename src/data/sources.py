"""EchoNet source discovery, traces, frames, and labels."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


def locate_dataset_root(data_root_override: Optional[str] = None) -> Tuple[Path, Path, Path]:
    """Find the directory containing both FileList.csv and VolumeTracings.csv."""
    if data_root_override is not None:
        base = Path(data_root_override).expanduser()
        if not base.exists():
            raise FileNotFoundError(f"DATA_ROOT_OVERRIDE does not exist: {base}")
        candidates = list(base.rglob("FileList.csv"))
    else:
        search_roots = [Path("/kaggle/input"), Path("/content"), Path.cwd()]
        candidates = []
        for search_root in search_roots:
            if search_root.exists():
                try:
                    candidates.extend(search_root.rglob("FileList.csv"))
                except PermissionError:
                    pass
        candidates = list(dict.fromkeys(candidates))

    for filelist_path in candidates:
        root = filelist_path.parent
        if (root / "VolumeTracings.csv").exists():
            return root, filelist_path, root / "VolumeTracings.csv"

    listed = "\n".join(str(path) for path in candidates[:20]) or "(no FileList.csv files found)"
    raise FileNotFoundError(
        "Could not locate a folder containing BOTH FileList.csv and VolumeTracings.csv.\n"
        "Check that the EchoNet-Dynamic dataset has been added to this environment.\n"
        f"FileList candidates found:\n{listed}"
    )


def find_column(df: pd.DataFrame, candidates, required: bool = True):
    """Find a CSV column without depending on capitalization."""
    lower_map = {str(column).strip().lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    if required:
        raise KeyError(
            f"Could not find any of these columns: {candidates}. Found: {df.columns.tolist()}"
        )
    return None


def normalize_stem(value) -> str:
    return Path(str(value).strip()).stem


def trace_rows_to_array(group: pd.DataFrame, columns: Dict[str, str]) -> np.ndarray:
    # Preserve CSV row order: the first line is the long axis; subsequent lines are short axes.
    return group[[columns["x1"], columns["y1"], columns["x2"], columns["y2"]]].to_numpy(dtype=np.float32)


def trace_polygon_mask(trace_array, height: int, width: int):
    """Rasterize LV cavity polygon using short-axis endpoints (official EchoNet convention)."""
    if trace_array is None or len(trace_array) < 3:
        return None
    x = np.concatenate([trace_array[1:, 0], np.flip(trace_array[1:, 2])])
    y = np.concatenate([trace_array[1:, 1], np.flip(trace_array[1:, 3])])
    points = np.stack([np.rint(x), np.rint(y)], axis=1).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points.reshape(-1, 1, 2)], 1)
    return mask


def read_gray_frame(cap, frame_index: int, image_size: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.shape != (image_size, image_size):
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return frame.astype(np.uint8)


def get_ef_label(row, ef_col, edv_col, esv_col) -> float:
    ef = np.nan
    if ef_col is not None:
        ef = pd.to_numeric(pd.Series([row[ef_col]]), errors="coerce").iloc[0]
    if pd.isna(ef) and edv_col is not None and esv_col is not None:
        edv = pd.to_numeric(pd.Series([row[edv_col]]), errors="coerce").iloc[0]
        esv = pd.to_numeric(pd.Series([row[esv_col]]), errors="coerce").iloc[0]
        if pd.notna(edv) and pd.notna(esv) and edv > 0:
            # Already a percentage, even when the difference is under one point.
            return float(100.0 * (edv - esv) / edv)
    if pd.isna(ef):
        return np.nan
    # Some mirrors may store EF as a fraction rather than a percentage.
    if 0 <= float(ef) <= 1.0:
        ef = float(ef) * 100.0
    return float(ef)


