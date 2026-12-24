"""Propose ED/ES pairs from a video LV-area curve; settings need development validation."""
from dataclasses import asdict, dataclass
import math

import numpy as np


@dataclass(frozen=True)
class BeatSettings:
    smoothing_seconds: float = 0.1
    min_separation_seconds: float = 0.3
    min_prominence: float = 5.0
    min_ed_es_seconds: float = 0.05
    max_ed_es_seconds: float = 0.8

    def validate(self):
        values = asdict(self)
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("Beat settings must be finite and nonnegative")
        if self.max_ed_es_seconds < self.min_ed_es_seconds:
            raise ValueError("max_ed_es_seconds must be at least min_ed_es_seconds")


def _extrema(values, kind):
    """Interior extrema, with plateaus represented by their left middle index."""
    y = values if kind == "ED" else -values
    found = []
    i = 1
    while i < len(y) - 1:
        end = i
        while end + 1 < len(y) and y[end + 1] == y[i]:
            end += 1
        if end < len(y) - 1 and y[i] > y[i - 1] and y[end] > y[end + 1]:
            peak = (i + end) // 2
            # Prominence: descend until a higher peak or the segment boundary.
            left = peak
            while left > 0 and y[left - 1] <= y[peak]:
                left -= 1
            right = peak
            while right + 1 < len(y) and y[right + 1] <= y[peak]:
                right += 1
            prominence = y[peak] - max(np.min(y[left:peak + 1]), np.min(y[peak:right + 1]))
            found.append((peak, float(prominence)))
        i = end + 1
    return found


def select_beats(frame_indices, areas, fps, settings=None):
    """Return smoothed curve, candidate extrema, accepted pairs, and flags.

    Frame gaps and non-finite or nonpositive areas break the curve; no smoothing or
    pairing crosses such a break. Time settings require a finite positive fps.
    Boundary extrema are not assumed to be complete phases. Pair records refer
    to source frame indices, not positions in the input arrays.
    """
    if settings is None:
        settings = BeatSettings()
    elif isinstance(settings, dict):
        settings = BeatSettings(**settings)
    settings.validate()
    indices = np.asarray(frame_indices)
    raw = np.asarray(areas, dtype=float)
    if indices.ndim != 1 or raw.ndim != 1 or len(indices) != len(raw):
        raise ValueError("frame_indices and areas must be equal-length one-dimensional sequences")
    if len(indices) and (not np.issubdtype(indices.dtype, np.integer) or np.any(np.diff(indices) <= 0)):
        raise ValueError("frame indices must be strictly increasing integers")
    smooth = np.full(len(raw), np.nan)
    result = {"smoothed_areas": smooth, "candidates": [], "pairs": [], "flags": [], "settings": asdict(settings)}
    if fps is None or not np.isfinite(fps) or fps <= 0:
        result["flags"].append("invalid_frame_rate: seconds-based selection unavailable")
        return result
    valid = np.isfinite(raw) & (raw > 0)
    if not np.all(valid):
        result["flags"].append("invalid_area_frames_break_curve")
    if len(indices) > 1 and np.any(np.diff(indices) != 1):
        result["flags"].append("missing_frame_indices_break_curve")
    window = max(1, int(round(settings.smoothing_seconds * fps)))
    if window % 2 == 0:
        window += 1
    sep = settings.min_separation_seconds * fps
    start = 0
    while start < len(raw):
        if not valid[start]:
            start += 1
            continue
        end = start + 1
        while end < len(raw) and valid[end] and indices[end] == indices[end - 1] + 1:
            end += 1
        segment = raw[start:end]
        half = window // 2
        # Edge-truncated moving average, with no fabricated or missing values.
        sm = np.array([np.mean(segment[max(0, i-half):min(len(segment), i+half+1)]) for i in range(len(segment))])
        smooth[start:end] = sm
        records = []
        for kind in ("ED", "ES"):
            extrema = _extrema(sm, kind)
            for pos, prom in extrema:
                rec = {"frame_index": int(indices[start + pos]), "phase": kind,
                       "area": float(sm[pos]), "prominence": prom,
                       "status": "candidate", "reason": "", "segment": int(start)}
                if prom < settings.min_prominence:
                    rec.update(status="rejected", reason="below_prominence")
                records.append(rec)
            eligible = [r for r in records if r["phase"] == kind and r["status"] == "candidate"]
            kept = []
            for rec in sorted(eligible, key=lambda r: (-r["prominence"], r["frame_index"])):
                if any(abs(rec["frame_index"] - k["frame_index"]) < sep for k in kept):
                    rec.update(status="rejected", reason="minimum_separation")
                else:
                    kept.append(rec)
        eds = sorted((r for r in records if r["phase"] == "ED" and r["status"] == "candidate"), key=lambda r: r["frame_index"])
        esses = sorted((r for r in records if r["phase"] == "ES" and r["status"] == "candidate"), key=lambda r: r["frame_index"])
        if len(segment):
            result["flags"].append(f"segment_{int(indices[start])}_{int(indices[end-1])}: boundary_cycles_incomplete_or_unknown")
        for i, ed in enumerate(eds):
            next_ed = eds[i + 1]["frame_index"] if i + 1 < len(eds) else math.inf
            choices = [es for es in esses if ed["frame_index"] < es["frame_index"] < next_ed]
            eligible = []
            for es in choices:
                delta = (es["frame_index"] - ed["frame_index"]) / fps
                if not settings.min_ed_es_seconds <= delta <= settings.max_ed_es_seconds:
                    es.update(status="rejected", reason="ed_es_timing")
                else:
                    eligible.append(es)
            if not eligible:
                ed.update(status="rejected", reason="no_following_eligible_es")
                continue
            chosen = min(eligible, key=lambda r: (r["area"], r["frame_index"]))
            ambiguous = len(eligible) > 1
            for es in eligible:
                if es is not chosen:
                    es.update(status="rejected", reason="ambiguous_alternative_es")
            ed.update(status="accepted", reason="")
            chosen.update(status="accepted", reason="")
            result["pairs"].append({"ed_frame": ed["frame_index"], "es_frame": chosen["frame_index"],
                                    "ed_area": ed["area"], "es_area": chosen["area"],
                                    "ed_es_seconds": (chosen["frame_index"] - ed["frame_index"]) / fps,
                                    "ambiguous": ambiguous})
        for rec in records:
            if rec["status"] == "candidate":
                rec.update(status="rejected", reason="no_preceding_ed")
        result["candidates"].extend(sorted(records, key=lambda r: (r["frame_index"], r["phase"])))
        start = end
    return result

