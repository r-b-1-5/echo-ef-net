"""Training and reference diagnostic plots."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from .prediction import simpson_volume_from_binary_mask

def save_training_plots(history: dict, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    epoch_axis = np.arange(1, len(history["train_total"]) + 1)
    axes[0, 0].plot(epoch_axis, history["train_total"], label="Train total")
    axes[0, 0].plot(epoch_axis, history["val_total"], label="Val total")
    axes[0, 0].set_title("Combined objective")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(epoch_axis, history["train_ce"], label="Train CE")
    axes[0, 1].plot(epoch_axis, history["val_ce"], label="Val CE")
    axes[0, 1].plot(epoch_axis, history["train_dice_loss"], "--", label="Train soft Dice loss")
    axes[0, 1].plot(epoch_axis, history["val_dice_loss"], "--", label="Val soft Dice loss")
    axes[0, 1].set_title("Segmentation loss components")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(epoch_axis, history["train_dice"], label="Train Dice")
    axes[1, 0].plot(epoch_axis, history["val_dice"], label="Val Dice")
    axes[1, 0].set_title("Foreground LV Dice")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Dice")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(epoch_axis, history["train_ef_mae"], label="Train EF MAE")
    axes[1, 1].plot(epoch_axis, history["val_ef_mae"], label="Val EF MAE")
    axes[1, 1].set_title("EF MAE (percentage points)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("MAE (%)")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(epoch_axis, history["lr"], marker="o")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title("Learning-rate schedule")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_dir / "learning_rate.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_reference_simpson_demo(prepared: dict, n_discs: int, output_dir: Path) -> None:
    example_mask = prepared["train"]["masks"][0, 0]
    example_volume, example_length, example_widths = simpson_volume_from_binary_mask(
        example_mask, n_discs=n_discs
    )
    print("Hard-mask Simpson geometry check (training reference ED mask):")
    print("  Long axis (pixels) :", round(example_length, 2))
    print(f"  {n_discs} widths (pixels) :", np.round(example_widths, 2).tolist())
    print("  ED volume (pixel³) :", round(example_volume, 2))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(np.arange(1, n_discs + 1), example_widths)
    ax.set_xlabel("Short-axis disc number (apex → base)")
    ax.set_ylabel("Diameter (pixels)")
    ax.set_title(f"{n_discs} short-axis diameters from one reference LV mask")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_dir / "reference_simpson_geometry.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

