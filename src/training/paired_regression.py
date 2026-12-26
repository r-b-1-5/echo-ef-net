"""Scratch training and annotated-pair diagnostics for the direct and joint heads."""

from dataclasses import asdict
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import EchoNetPairs
from ..evaluation.prediction import DIRECT_COLUMNS
from ..evaluation.reporting import evaluate_test_split, volume_order_counts
from ..models.paired_regression import build_regression_model
from ..progress import progress
from ..utils import seed_everything
from .engine import restore_best_checkpoint, train_model
from .single_frame import _project_revision


def _targets(dataset):
    volumes = dataset.meta[["EDV_clinical", "ESV_clinical"]].to_numpy(dtype=np.float32)
    return np.column_stack((dataset.ef, volumes)).astype(np.float32)


class RegressionPairs(EchoNetPairs):
    """Keep all three study targets together through shuffling and shared flips."""

    def __init__(self, split_data, augment=False):
        super().__init__(split_data, augment)
        self.targets = torch.from_numpy(_targets(self))
        if not torch.isfinite(self.targets).all():
            raise ValueError("Direct training requires finite EF, EDV and ESV labels")

    def __getitem__(self, idx):
        images, masks, _ = super().__getitem__(idx)
        return images, masks, self.targets[idx]


def direct_metrics(target, prediction):
    """MAE on complete (EF, EDV, ESV) triples, retaining volume-order inversions."""
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if target.shape != prediction.shape or target.ndim != 2 or target.shape[1] != 3:
        raise ValueError("Expected aligned EF, EDV, ESV arrays of shape (studies, 3)")
    valid = np.isfinite(target).all(axis=1) & np.isfinite(prediction).all(axis=1)
    mae = np.abs(target[valid] - prediction[valid]).mean(axis=0).tolist() if valid.any() else [None] * 3
    return {
        "studies": len(target), "valid": int(valid.sum()),
        "ef_mae_pp": mae[0], "edv_mae": mae[1], "esv_mae": mae[2],
        "volume_diagnostics": volume_order_counts(prediction[:, 1], prediction[:, 2]),
    }


def _plot_history(history, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    epochs = range(1, len(history["train_total"]) + 1)
    for ax, (key, label) in zip(axes.flat, (
        ("total", "Total loss"), ("direct_ef_mae_pp", "Direct EF MAE (pp)"),
        ("direct_edv_mae", "EDV MAE (FileList units)"), ("direct_esv_mae", "ESV MAE (FileList units)"),
    )):
        for split in ("train", "val"):
            ax.plot(epochs, history[f"{split}_{key}"], ".-", label=split)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def _evaluate(model, dataset, loader, device, config, split):
    metrics = {}
    if config.ef_method == "both":
        result = evaluate_test_split(model, loader, dataset, device, config)
        prediction = result["test_results"]["direct"]
        simpson = {"valid_hard": int(result["valid_hard"].sum()),
                   "volume_diagnostics": result["volume_diagnostics"]}
        for name in ("seg_dice", "seg_iou", "mean_per_frame_dice", "std_per_frame_dice",
                     "mean_per_frame_iou", "std_per_frame_iou", "soft_ef_mae", "hard_ef_mae",
                     "hard_ef_rmse", "hard_ef_r2"):
            simpson[name] = float(result[name]) if np.isfinite(result[name]) else None
        metrics["simpson"] = simpson
    else:
        batches = []
        for images, _, _ in progress(loader, config.progress, desc=f"Evaluate {split}", leave=False):
            _, direct = model(images.to(device))
            batches.append(direct.cpu().numpy())
        prediction = np.concatenate(batches)
        table = dataset.meta.copy()
        table["EF_clinical_pct"] = dataset.ef
        table[DIRECT_COLUMNS] = prediction
        table.to_csv(config.resolved_output_dir / f"{split}_predictions.csv", index=False)
    metrics["direct"] = direct_metrics(_targets(dataset), prediction)
    return metrics


def run_regression(config, prepared, device):
    """Train on annotated pairs and restore the best validation checkpoint."""
    seed_everything(config.seed)
    output = config.resolved_output_dir
    model, provenance = build_regression_model(device, config.ef_method)
    loader_args = dict(batch_size=config.batch_size, num_workers=config.num_workers,
                       pin_memory=device.type == "cuda")
    train = DataLoader(RegressionPairs(prepared["train"], augment=True), shuffle=True, **loader_args)
    val = DataLoader(RegressionPairs(prepared["val"]), **loader_args)
    history, best, path = train_model(model, train, val, device, config, provenance)
    restore_best_checkpoint(model, path, device, provenance)
    torch.save(model.state_dict(), output / "best_local_unet_echonet_state_dict.pth")
    if config.plots == "on":
        _plot_history(history, output)
    split = "validation" if config.validation_only else "test"
    dataset = EchoNetPairs(prepared["val" if config.validation_only else "test"])
    metrics = _evaluate(model, dataset, DataLoader(dataset, **loader_args), device, config, split)
    summary = {
        "input": "annotated ED/ES pairs", "evaluated_split": split,
        "initialization": "scratch", "model_provenance": provenance,
        "project_revision": _project_revision(), "config": asdict(config),
        "checkpoint": str(path), "best_validation_loss": best,
        "usable_studies": {name: len(data["ef"]) for name, data in prepared.items()},
        "metrics": metrics,
    }
    (output / "run_summary.txt").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Annotated {split} pairs:", metrics)
    return model, metrics
