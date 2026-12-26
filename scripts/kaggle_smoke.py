"""Run a bounded, auditable smoke check on an attached EchoNet dataset."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from src.data import find_column, locate_dataset_root, normalize_stem
from src.config import config_from_args, load_config_settings


def required_artifacts(config):
    """Return results and model files relative to the run directory."""
    predictions = "validation_predictions.csv" if config.validation_only else "test_predictions.csv"
    results = [predictions, "run_summary.txt"]
    two_stage = config.training_mode == "two_stage"
    if two_stage:
        results.append("all_beats.csv")
    stages = ("single_frame", "paired") if two_stage else (config.training_mode,)
    models = []
    for mode in stages:
        prefix = f"{mode}/" if two_stage else ""
        if two_stage:
            results.extend([prefix + predictions, prefix + "run_summary.txt"])
        tag = "single_frame_" if mode == "single_frame" else ""
        stem = f"{prefix}best_{tag}{config.architecture}_echonet"
        models.extend([stem + ".pth", stem + "_state_dict.pth"])
    return results, models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset-version", required=True, help="Kaggle dataset slug and version as shown in Input")
    parser.add_argument("--output-dir", default="/kaggle/working/echo_ef_smoke")
    parser.add_argument("--config", default="configs/kaggle_smoke.yaml")
    parser.add_argument("--run-kind", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--discard-model-files", action="store_true",
                        help="Remove model files after successful evaluation and artifact checks")
    args = parser.parse_args()
    root, filelist, traces = locate_dataset_root(args.data_root)
    output = Path(args.output_dir)
    config_path = Path(args.config).resolve()
    settings = load_config_settings(config_path)
    command = [sys.executable, "-m", "src.train", "--config", str(config_path),
               "--data-root", str(root), "--output-dir", str(output)]
    command.append("--validation-only" if args.run_kind == "smoke" else "--no-validation-only")
    resolved = config_from_args(command[3:])
    files = pd.read_csv(filelist)
    trace_data = pd.read_csv(traces)
    file_col = find_column(files, ["FileName", "filename", "video", "video_name"])
    split_col = find_column(files, ["Split"])
    ef = find_column(files, ["EF", "EjectionFraction", "Ejection_Fraction"], required=False)
    edv = find_column(files, ["EDV", "EndDiastolicVolume"], required=False)
    esv = find_column(files, ["ESV", "EndSystolicVolume"], required=False)
    if resolved.training_mode == "two_stage" and resolved.ef_method in ("direct", "both") and (edv is None or esv is None):
        raise ValueError("Direct volume training needs EDV and ESV in FileList.csv. Use ef_method=simpson for EF-only data.")
    if ef is None and (edv is None or esv is None):
        raise ValueError("FileList.csv needs EF or both EDV and ESV")
    trace_file = find_column(trace_data, ["FileName", "filename"])
    frame = find_column(trace_data, ["Frame"])
    for col in ("X1", "Y1", "X2", "Y2"):
        find_column(trace_data, [col])
    if args.run_kind == "smoke":
        files = files[files[split_col].astype(str).str.strip().str.upper().isin({"TRAIN", "TRAINING", "VAL", "VALID", "VALIDATION"})].copy()
        allowed = set(files[file_col].map(normalize_stem))
        trace_data = trace_data[trace_data[trace_file].map(normalize_stem).isin(allowed)].copy()
    videos = [p for p in (root / "Videos").rglob("*") if p.is_file() and p.suffix.lower() in {".avi", ".mp4"} and (args.run_kind != "smoke" or p.stem in allowed)]
    video_keys = [p.stem for p in videos]
    if len(video_keys) != len(set(video_keys)):
        raise ValueError("Duplicate video study IDs detected")
    keys = files[file_col].map(normalize_stem)
    trace_data = trace_data.assign(_key=trace_data[trace_file].map(normalize_stem))
    traced = set(trace_data.groupby("_key")[frame].nunique().loc[lambda x: x >= 2].index)
    matched = keys.isin(set(video_keys) & traced)
    counts = files.loc[matched, split_col].astype(str).str.strip().str.upper().value_counts().to_dict()
    print(f"Dataset root: {root}\nFileList columns: {files.columns.tolist()}\nTrace columns: {trace_data.columns.tolist()}", flush=True)
    print(f"Video files: {len(videos)}; rows with video and at least two traced frames by split: {counts}", flush=True)
    split_aliases = [{"TRAIN", "TRAINING"}, {"VAL", "VALID", "VALIDATION"}]
    if args.run_kind == "full":
        split_aliases.append({"TEST", "TESTING"})
    for aliases in split_aliases:
        if not any(counts.get(name, 0) for name in aliases):
            raise RuntimeError(f"No matched rows for split aliases {sorted(aliases)}")

    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Output directory must be empty to avoid stale artifacts: {output}")
    output.mkdir(parents=True, exist_ok=True)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True)
    status = subprocess.run(["git", "status", "--porcelain"], text=True, capture_output=True)
    if revision.returncode or status.returncode or status.stdout.strip():
        raise RuntimeError("Use a clean Git checkout so the exact code revision can be recorded")
    provenance = {"run_kind": args.run_kind, "dataset_version": args.dataset_version, "dataset_root": str(root),
                  "code_revision": revision.stdout.strip(), "command": command, "settings": settings,
                  "resolved_settings": asdict(resolved),
                  "preflight_matched_rows": counts}
    provenance_path = output / f"{args.run_kind}_provenance.json"
    log_path = output / f"{args.run_kind}_run.log"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Running:", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1,
                                   env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        result = process.wait()
    if result:
        raise RuntimeError(f"Training failed with exit code {result}; see {log_path}")
    required, model_files = required_artifacts(resolved)
    for name in required + model_files:
        path = output / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty required artifact: {path}")
    provenance["run_summary"] = (output / "run_summary.txt").read_text(encoding="utf-8")
    provenance["artifact_directory"] = str(output.resolve())
    provenance["model_files_retained"] = not args.discard_model_files
    provenance["model_files"] = model_files
    if args.discard_model_files:
        for name in model_files:
            (output / name).unlink()
        print("Removed model files after successful evaluation:", ", ".join(model_files))
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"{args.run_kind.capitalize()} run completed; inspect {output / 'run_summary.txt'} and retain the output directory.")


if __name__ == "__main__":
    main()
