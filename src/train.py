"""Command-line entry point for training and evaluating the EchoNet U-Net model."""

from __future__ import annotations

from dataclasses import asdict, replace
import json

import torch

from .config import config_from_args
from .data import build_dataloaders, prepare_splits
from .evaluation import save_all_evaluation_artifacts, save_run_summary
from .training.objectives import soft_simpson_volume
from .models import build_model
from .training import restore_best_checkpoint, train_model
from .utils import get_device, print_environment, save_training_pair_example, seed_everything


def run(config):
    if config.training_mode == "single_frame":
        from .training.single_frame import run_single_frame
        return run_single_frame(config)
    if config.training_mode == "two_stage":
        return run_two_stage(config)
    return run_paired(config)


def run_two_stage(config):
    """Train independent scratch models on one cohort, then connect them on video."""
    from .evaluation.two_stage import evaluate_videos
    from .training.single_frame import _project_revision, run_single_frame

    output = config.resolved_output_dir
    device = get_device()
    prepared = prepare_splits(config)
    print("Stage 1/2 | Frame segmentation from scratch")
    frame_config = replace(config, output_dir=str(output / "single_frame"),
                           training_mode="single_frame", ef_method=None)
    selector, _ = run_single_frame(frame_config, prepared)
    print("Stage 2/2 | Paired U-Net from scratch:", config.ef_method)
    paired_config = replace(config, output_dir=str(output / "paired"))
    if config.ef_method == "simpson":
        paired, diagnostics = run_paired(paired_config, prepared)
    else:
        from .training.paired_regression import run_regression
        paired, diagnostics = run_regression(paired_config, prepared, device)
    del diagnostics  # Release annotated-pair arrays before video inference.

    split = "val" if config.validation_only else "test"
    metrics = evaluate_videos(prepared[split], selector, paired, device, config)
    summary = {
        "training_mode": config.training_mode, "ef_method": config.ef_method,
        "initialization": "scratch for both U-Nets", "project_revision": _project_revision(),
        "device": str(device), "config": asdict(config),
        "usable_studies": {name: len(data["ef"]) for name, data in prepared.items()},
        "exclusions": {name: data["exclusions"] for name, data in prepared.items()},
        "annotated_frame_summaries": ["single_frame/run_summary.txt", "paired/run_summary.txt"],
        "checkpoints": ["single_frame/best_single_frame_local_unet_echonet.pth", "paired/best_local_unet_echonet.pth"],
        "evaluated_split": "validation" if config.validation_only else "test",
        "study_rule": config.video_pair_selection,
        "units": {"ef": "percent", "simpson_volumes": "relative pixel^3", "direct_volumes": "FileList units"},
        "video": metrics,
    }
    (output / "run_summary.txt").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Video predictions on", split, json.dumps(metrics, indent=2))
    return (selector, paired), metrics


def run_paired(config, prepared=None):
    output_dir = config.resolved_output_dir
    seed_everything(config.seed)
    device = get_device()
    print_environment(config, device)

    if prepared is None:
        prepared = prepare_splits(config)
    datasets, loaders = build_dataloaders(prepared, config, device)
    train_ds, val_ds, test_ds = datasets
    train_loader, val_loader, test_loader = loaders
    if config.plots == "on" and config.max_plot_examples > 0:
        save_training_pair_example(train_ds, output_dir)

    model, model_source = build_model(device, image_size=config.image_size, architecture=config.architecture, repo_dir=config.model_repo)

    # Differentiable Simpson sanity check from the notebook.
    probe = torch.zeros(
        2, config.image_size, config.image_size, device=device, requires_grad=True
    )
    with torch.no_grad():
        probe[:, 35:85, 42:70] = 0.8
    probe.requires_grad_(True)
    probe_vol = soft_simpson_volume(probe, n_discs=config.simpson_discs)
    probe_vol.sum().backward()
    print("Differentiable Simpson sanity check:")
    print("  Volumes (pixel³ relative units):", probe_vol.detach().cpu().numpy().round(2).tolist())
    print("  Gradient finite:", bool(torch.isfinite(probe.grad).all()) if probe.grad is not None else
          "gradient is non-leaf in this probe")
    print("  Discs per phase:", config.simpson_discs)
    print("  Training objective: CE + soft Dice + (EF MAE in percentage points / 100)")

    history, best_val, best_checkpoint = train_model(
        model, train_loader, val_loader, device, config, model_source
    )
    restore_best_checkpoint(model, best_checkpoint, device, model_source)
    metrics = save_all_evaluation_artifacts(
        model, history, prepared, val_loader if config.validation_only else test_loader,
        val_ds if config.validation_only else test_ds, device, config
    )
    save_run_summary(model, model_source, prepared, best_val, metrics, device, config)
    return model, metrics


def main(args=None):
    config = config_from_args(args)
    run(config)


if __name__ == "__main__":
    main()
