"""Training loop, validation objective, and checkpoint management."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .objectives import combined_objective
from .early_stopping import EarlyStopping
from ..progress import progress


def paired_objective(output, masks, targets, config):
    """Return scalar losses and the EF estimate used by the epoch diagnostics."""
    if isinstance(output, tuple):
        logits, direct = output
        if targets.shape != direct.shape or direct.ndim != 2 or direct.shape[1] != 3:
            raise ValueError("Expected aligned EF, EDV, ESV targets and predictions")
        clinical_ef = targets[:, 0]
        mae = (direct.float() - targets).abs().mean(dim=0)
        losses = {"direct_loss": mae.mean() / 100.0, "direct_ef_mae_pp": mae[0],
                  "direct_edv_mae": mae[1], "direct_esv_mae": mae[2]}
        if logits is None:
            losses["total"] = losses["direct_loss"]
            return losses, direct[:, 0], clinical_ef
    else:
        logits, clinical_ef, losses = output, targets, {}
    simpson = combined_objective(
        logits.float(), masks, clinical_ef,
        ef_loss_weight=config.ef_loss_weight, n_discs=config.simpson_discs,
    )
    losses.update({key: simpson[key] for key in ("total", "ce", "dice_loss", "dice", "ef_mae_pct")})
    if "direct_loss" in losses:
        losses["total"] = losses["total"] + config.direct_loss_weight * losses["direct_loss"]
    return losses, simpson["ef_pred_soft"], clinical_ef


def _metrics_line(metrics):
    return " | ".join(f"{key}={value:.4f}" for key, value in metrics.items())


def run_one_epoch(
    model,
    loader,
    device,
    optimizer,
    scaler,
    config,
    training: bool = True,
):
    model.train(training)
    sums = defaultdict(float)
    n_samples = 0
    all_ef_pred, all_ef_true = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_idx, (images, masks, targets) in enumerate(progress(loader, config.progress, desc="Train" if training else "Validation", leave=False), start=1):
            images = images.to(device, dtype=torch.float32, non_blocking=True)
            masks = masks.to(device, dtype=torch.long, non_blocking=True)
            targets = targets.to(device, dtype=torch.float32, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=config.use_amp):
                output = model(images)
            # Geometry/loss calculations remain float32 for stable eigendecomposition/grid sampling.
            losses, predicted_ef, clinical_ef = paired_objective(output, masks, targets, config)

            if training:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            batch_size_now = images.size(0)
            for key, value in losses.items():
                sums[key] += value.detach().item() * batch_size_now
            n_samples += batch_size_now
            all_ef_pred.extend(predicted_ef.detach().cpu().numpy().tolist())
            all_ef_true.extend(clinical_ef.detach().cpu().numpy().tolist())

            if training and batch_idx % 100 == 0:
                print(f"    batch {batch_idx:4d}/{len(loader):4d} | {_metrics_line(losses)}")

    return (
        {key: value / max(n_samples, 1) for key, value in sums.items()},
        np.asarray(all_ef_pred),
        np.asarray(all_ef_true),
    )


def train_model(model, train_loader, val_loader, device, config, model_source):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.cuda.amp.GradScaler(enabled=config.use_amp)
    history = {"lr": []}
    best_val = float("inf")
    early_stopping = EarlyStopping(config.early_stopping, config.early_stopping_patience)
    best_checkpoint = config.resolved_output_dir / f"best_{config.architecture}_echonet.pth"

    print("Starting training")
    print(f"  Train studies : {len(train_loader.dataset):,}")
    print(f"  Val studies   : {len(val_loader.dataset):,}")
    print(f"  Epochs        : {config.epochs}")
    print(f"  Batch size    : {config.batch_size}")
    print(f"  Learning rate : {config.learning_rate}")
    print("  EF method     :", model_source.get("ef_method", "simpson"))

    for epoch in range(1, config.epochs + 1):
        train_metrics, _, _ = run_one_epoch(
            model, train_loader, device, optimizer, scaler, config, training=True
        )
        val_metrics, _, _ = run_one_epoch(
            model, val_loader, device, optimizer, scaler, config, training=False
        )
        should_stop = early_stopping.update(val_metrics["total"])
        scheduler.step(val_metrics["total"])
        current_lr = optimizer.param_groups[0]["lr"]

        for key in train_metrics:
            history_key = "ef_mae" if key == "ef_mae_pct" else key
            history.setdefault(f"train_{history_key}", []).append(train_metrics[key])
            history.setdefault(f"val_{history_key}", []).append(val_metrics[key])
        history["lr"].append(current_lr)

        print(f"\nEpoch {epoch:02d}/{config.epochs}")
        print("  TRAIN |", _metrics_line(train_metrics))
        print("  VAL   |", _metrics_line(val_metrics))
        print(f"  Learning rate: {current_lr:.2e}")

        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            torch.save({
                "model_provenance": model_source,
                "initialization": "scratch",
                "image_size": config.image_size,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_total": best_val,
                "history": history,
            }, best_checkpoint)
            print(
                f"  >>> Best checkpoint saved: {best_checkpoint.name} "
                f"(val total={best_val:.4f})"
            )

        if should_stop:
            print(f"Early stopping after epoch {epoch}: validation loss did not improve for {config.early_stopping_patience} epochs.")
            break

    print("\nTraining completed.")
    print("Best validation combined loss:", f"{best_val:.4f}")
    print("Checkpoint:", best_checkpoint)
    return history, best_val, best_checkpoint


def restore_best_checkpoint(model, checkpoint_path: Path, device, model_source):
    """Restore the checkpoint selected by the combined validation objective."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("model_provenance") != model_source:
        raise ValueError("checkpoint model provenance does not match the selected model")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(
        f"Loaded best checkpoint from epoch {checkpoint['epoch']} "
        f"| val total={checkpoint['best_val_total']:.4f}"
    )
    return checkpoint
