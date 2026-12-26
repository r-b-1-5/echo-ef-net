"""Held-out evaluation, Simpson EF estimation, plots, and run artifacts."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from ..utils import save_pipeline_flowchart

from .prediction import DIRECT_COLUMNS, predict_split
from .plots import save_training_plots, save_reference_simpson_demo


def volume_order_counts(edv, esv):
    """Count finite volume pairs and those with ESV at least as large as EDV."""
    edv, esv = np.asarray(edv), np.asarray(esv)
    if edv.shape != esv.shape:
        raise ValueError("EDV and ESV arrays must have the same shape")
    comparable = np.isfinite(edv) & np.isfinite(esv)
    return {
        "esv_ge_edv": int(np.count_nonzero(comparable & (esv >= edv))),
        "comparable": int(np.count_nonzero(comparable)),
        "unavailable": int(comparable.size - np.count_nonzero(comparable)),
    }


def evaluate_test_split(model, test_loader, test_ds, device, config):
    output_dir = config.resolved_output_dir
    label = "validation" if config.validation_only else "test"
    test_results = predict_split(
        model, test_loader, test_ds, device,
        n_discs=config.simpson_discs, split_name=label, progress_mode=config.progress,
    )
    print(f"{label.capitalize()} predictions generated:")
    for key in [
        "images", "masks_true", "masks_pred", "probs", "clinical_ef", "soft_ef",
        "soft_edv_px3", "soft_esv_px3", "hard_edv_px3", "hard_esv_px3", "hard_ef",
    ]:
        print(f"  {key:16s}: {np.asarray(test_results[key]).shape}")
    print("  Hard-mask EF available:", int(np.isfinite(test_results["hard_ef"]).sum()), "/", len(test_ds))

    # Pixel-wise segmentation metrics over both ED and ES phases.
    y_true = test_results["masks_true"].reshape(-1).astype(np.uint8)
    y_pred = test_results["masks_pred"].reshape(-1).astype(np.uint8)
    intersection = int(np.logical_and(y_true == 1, y_pred == 1).sum())
    union = int(np.logical_or(y_true == 1, y_pred == 1).sum())
    seg_dice = (2 * intersection) / (int((y_true == 1).sum()) + int((y_pred == 1).sum()) + 1e-8)
    seg_iou = intersection / (union + 1e-8)

    per_image_dice, per_image_iou = [], []
    for index in range(len(test_ds)):
        for phase in [0, 1]:
            gt = test_results["masks_true"][index, phase].astype(bool)
            pr = test_results["masks_pred"][index, phase].astype(bool)
            inter = np.logical_and(gt, pr).sum()
            denom = gt.sum() + pr.sum()
            uni = np.logical_or(gt, pr).sum()
            per_image_dice.append((2 * inter) / (denom + 1e-8))
            per_image_iou.append(inter / (uni + 1e-8))

    print(f"\nSegmentation metrics on {label} split:")
    print(f"  Global foreground Dice : {seg_dice:.4f}")
    print(f"  Global foreground IoU  : {seg_iou:.4f}")
    print(f"  Mean per-frame Dice     : {np.mean(per_image_dice):.4f} ± {np.std(per_image_dice):.4f}")
    print(f"  Mean per-frame IoU      : {np.mean(per_image_iou):.4f} ± {np.std(per_image_iou):.4f}")

    clinical = test_results["clinical_ef"]
    soft_pred = np.clip(test_results["soft_ef"], 0, 100)
    hard_pred = test_results["hard_ef"]
    valid_hard = np.isfinite(hard_pred)
    volume_diagnostics = {
        mask: volume_order_counts(test_results[f"{mask}_edv_px3"], test_results[f"{mask}_esv_px3"])
        for mask in ("soft", "hard")
    }
    for mask, counts in volume_diagnostics.items():
        print(f"  {mask.capitalize()}-mask ESV >= EDV: {counts['esv_ge_edv']}/{counts['comparable']} comparable; unavailable: {counts['unavailable']}")
    # Do not silently drop non-finite soft predictions from the aggregate.
    soft_ef_mae = mean_absolute_error(clinical, soft_pred) if np.isfinite(soft_pred).all() else np.nan
    hard_ef_mae = mean_absolute_error(clinical[valid_hard], hard_pred[valid_hard]) if valid_hard.any() else np.nan
    hard_ef_rmse = (
        mean_squared_error(clinical[valid_hard], hard_pred[valid_hard]) ** 0.5
        if valid_hard.any() else np.nan
    )
    hard_ef_r2 = r2_score(clinical[valid_hard], hard_pred[valid_hard]) if valid_hard.sum() > 1 else np.nan
    print("\nEF comparison against released clinical EF label:")
    print(f"  Soft-mask Simpson EF MAE: {soft_ef_mae:.2f} percentage points")
    if not np.isfinite(soft_pred).all():
        print("  Soft-mask EF MAE unavailable: non-finite predictions are present.")
    if valid_hard.sum() > 0:
        print(f"  Hard-mask Simpson EF MAE: {hard_ef_mae:.2f} percentage points")
        print(f"  Hard-mask EF RMSE       : {hard_ef_rmse:.2f} percentage points")
        print(f"  Hard-mask EF R²         : {hard_ef_r2:.3f}")
    else:
        print("  No valid hard-mask EF estimates; inspect predicted masks and adjust the mask threshold / training.")

    # Save row-level test results for reproducibility.
    results_table = test_results["meta"].copy()
    results_table["EF_clinical_pct"] = clinical
    if "direct" in test_results:
        results_table[DIRECT_COLUMNS] = test_results["direct"]
    results_table["EF_soft_simpson_pct"] = soft_pred
    results_table["EDV_soft_pixel3"] = test_results["soft_edv_px3"]
    results_table["ESV_soft_pixel3"] = test_results["soft_esv_px3"]
    results_table["EDV_hard_pixel3"] = test_results["hard_edv_px3"]
    results_table["ESV_hard_pixel3"] = test_results["hard_esv_px3"]
    results_table["EF_hard_simpson_pct"] = hard_pred
    results_table["HFrEF_task_true_EF_lt_50"] = clinical < config.task_ef_threshold
    results_table["HFrEF_task_pred_EF_lt_50"] = hard_pred < config.task_ef_threshold
    results_csv = output_dir / f"{label}_predictions.csv"
    results_table.to_csv(results_csv, index=False)
    print(f"\nSaved study-level {label} predictions to:", results_csv)

    # EF agreement and Bland–Altman analysis using valid hard-mask EF estimates.
    if valid_hard.sum() > 1:
        true_valid = clinical[valid_hard]
        pred_valid = hard_pred[valid_hard]
        mean_pair = (true_valid + pred_valid) / 2.0
        diff_pair = pred_valid - true_valid
        bias = float(np.mean(diff_pair))
        sd_diff = float(np.std(diff_pair, ddof=1))
        loa_low, loa_high = bias - 1.96 * sd_diff, bias + 1.96 * sd_diff
        if config.plots == "on":
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].scatter(true_valid, pred_valid, alpha=0.55, s=22)
            axes[0].plot([0, 100], [0, 100], "k--", linewidth=1)
            axes[0].set_xlim(0, 100)
            axes[0].set_ylim(0, 100)
            axes[0].set_xlabel("Clinical EF (%)")
            axes[0].set_ylabel("Hard-mask Simpson EF (%)")
            axes[0].set_title("EF agreement: predicted vs clinical")
            axes[0].grid(alpha=0.25)
            axes[1].scatter(mean_pair, diff_pair, alpha=0.55, s=22)
            axes[1].axhline(bias, color="black", linestyle="--", label=f"Bias = {bias:.1f}")
            axes[1].axhline(loa_low, color="red", linestyle=":", label=f"Lower 95% LoA = {loa_low:.1f}")
            axes[1].axhline(loa_high, color="red", linestyle=":", label=f"Upper 95% LoA = {loa_high:.1f}")
            axes[1].set_xlabel("Mean of clinical and predicted EF (%)")
            axes[1].set_ylabel("Predicted − clinical EF (%)")
            axes[1].set_title("Bland–Altman plot")
            axes[1].legend(fontsize=8)
            axes[1].grid(alpha=0.25)
            plt.tight_layout()
            fig.savefig(output_dir / "ef_agreement_bland_altman.png", dpi=180, bbox_inches="tight")
            plt.close(fig)
        print(f"Bland–Altman bias: {bias:.2f} percentage points")
        print(f"95% limits of agreement: [{loa_low:.2f}, {loa_high:.2f}]")

    # Task-specific binary classification: EF < 50% is positive by user request.
    valid_cls = np.isfinite(hard_pred)
    y_true_cls = (clinical[valid_cls] < config.task_ef_threshold).astype(int)
    y_pred_cls = (hard_pred[valid_cls] < config.task_ef_threshold).astype(int)
    print(f"\nTask-defined reduced-EF classification (threshold EF < {config.task_ef_threshold:.0f}%):")
    classification_metrics = {}
    if len(y_true_cls) > 0:
        classification_metrics = {
            "accuracy": accuracy_score(y_true_cls, y_pred_cls),
            "precision": precision_score(y_true_cls, y_pred_cls, zero_division=0),
            "recall": recall_score(y_true_cls, y_pred_cls, zero_division=0),
            "f1": f1_score(y_true_cls, y_pred_cls, zero_division=0),
        }
        print("  Samples evaluated:", len(y_true_cls))
        print("  Accuracy :", f"{classification_metrics['accuracy']:.4f}")
        print("  Precision:", f"{classification_metrics['precision']:.4f}")
        print("  Recall   :", f"{classification_metrics['recall']:.4f}")
        print("  F1       :", f"{classification_metrics['f1']:.4f}")
        print("\nClassification report:")
        print(classification_report(
            y_true_cls, y_pred_cls, labels=[0, 1],
            target_names=["EF ≥ 50%", "EF < 50%"], zero_division=0,
        ))
        if config.plots == "on":
            cm = confusion_matrix(y_true_cls, y_pred_cls, labels=[0, 1])
            fig, ax = plt.subplots(figsize=(5, 4))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1], ["Pred ≥50%", "Pred <50%"])
            ax.set_yticks([0, 1], ["True ≥50%", "True <50%"])
            ax.set_title("Confusion matrix — task EF < 50%")
            for (i, j), value in np.ndenumerate(cm):
                ax.text(j, i, str(value), ha="center", va="center", fontsize=12)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            fig.savefig(output_dir / "hfre_task_confusion_matrix.png", dpi=180, bbox_inches="tight")
            plt.close(fig)
        if len(np.unique(y_true_cls)) == 2:
            reduced_ef_score = config.task_ef_threshold - hard_pred[valid_cls]
            auc = roc_auc_score(y_true_cls, reduced_ef_score)
            if config.plots == "on":
                fpr, tpr, _ = roc_curve(y_true_cls, reduced_ef_score)
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
                ax.plot([0, 1], [0, 1], "k--")
                ax.set_xlabel("False positive rate")
                ax.set_ylabel("True positive rate")
                ax.set_title("ROC — task-defined EF < 50%")
                ax.legend()
                ax.grid(alpha=0.25)
                plt.tight_layout()
                fig.savefig(output_dir / "hfre_task_roc.png", dpi=180, bbox_inches="tight")
                plt.close(fig)
            classification_metrics["roc_auc"] = auc
            print("  ROC-AUC  :", f"{auc:.4f}")
        else:
            print(f"  ROC-AUC not calculated: the {label} subset contains only one target class.")
    else:
        print("  No valid hard-mask EF estimates to classify.")

    if config.plots == "on":
        # Distribution plots for volumes and EF.
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].hist(test_results["hard_edv_px3"][np.isfinite(test_results["hard_edv_px3"])], bins=25)
        axes[0].set_title("Estimated EDV")
        axes[0].set_xlabel("pixel³ (relative)")
        axes[1].hist(test_results["hard_esv_px3"][np.isfinite(test_results["hard_esv_px3"])], bins=25)
        axes[1].set_title("Estimated ESV")
        axes[1].set_xlabel("pixel³ (relative)")
        axes[2].hist(hard_pred[np.isfinite(hard_pred)], bins=25)
        axes[2].axvline(config.task_ef_threshold, color="red", linestyle="--", label="50% task cutoff")
        axes[2].set_title("Hard-mask Simpson EF")
        axes[2].set_xlabel("EF (%)")
        axes[2].legend()
        for ax in axes:
            ax.grid(alpha=0.2)
        plt.tight_layout()
        fig.savefig(output_dir / "volume_ef_distributions.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    if config.plots == "on" and config.max_plot_examples > 0:
        # Show a bounded selection with reference and predicted contours.
        n_show = min(config.max_plot_examples, len(test_ds))
        fig, axes = plt.subplots(n_show, 4, figsize=(14, 3.2 * n_show))
        if n_show == 1:
            axes = axes.reshape(1, -1)
        for index in range(n_show):
            ed_img = test_results["images"][index, 0]
            es_img = test_results["images"][index, 1]
            ed_gt = test_results["masks_true"][index, 0]
            es_gt = test_results["masks_true"][index, 1]
            ed_pr = test_results["masks_pred"][index, 0]
            es_pr = test_results["masks_pred"][index, 1]
            axes[index, 0].imshow(ed_img, cmap="gray")
            axes[index, 0].contour(ed_gt, levels=[0.5], colors=["lime"], linewidths=1.4)
            axes[index, 0].set_title("ED frame + reference contour")
            axes[index, 1].imshow(ed_img, cmap="gray")
            axes[index, 1].contour(ed_pr, levels=[0.5], colors=["red"], linewidths=1.4)
            axes[index, 1].set_title("ED frame + predicted contour")
            axes[index, 2].imshow(es_img, cmap="gray")
            axes[index, 2].contour(es_gt, levels=[0.5], colors=["lime"], linewidths=1.4)
            axes[index, 2].set_title("ES frame + reference contour")
            axes[index, 3].imshow(es_img, cmap="gray")
            axes[index, 3].contour(es_pr, levels=[0.5], colors=["red"], linewidths=1.4)
            axes[index, 3].set_title("ES frame + predicted contour")
            for ax in axes[index]:
                ax.axis("off")
            ef_h = test_results["hard_ef"][index]
            ef_h_txt = f"{ef_h:.1f}%" if np.isfinite(ef_h) else "N/A"
            axes[index, 0].set_ylabel(
                f"Study {index + 1}\nClinical EF {test_results['clinical_ef'][index]:.1f}%\n"
                f"Soft EF {test_results['soft_ef'][index]:.1f}% | Hard EF {ef_h_txt}",
                rotation=0, labelpad=95, va="center", fontsize=9,
            )
        fig.suptitle(f"{label.capitalize()} examples: LV segmentation at ED and ES", y=1.002, fontsize=14)
        plt.tight_layout()
        fig.savefig(output_dir / f"five_{label}_segmentation_examples.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        # Predicted disc geometry for one held-out case.
        case_idx = 0
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        axes[0].imshow(test_results["images"][case_idx, 0], cmap="gray")
        axes[0].contour(test_results["masks_pred"][case_idx, 0], levels=[0.5], colors=["red"], linewidths=1.5)
        axes[0].set_title("Predicted ED LV mask")
        axes[1].imshow(test_results["images"][case_idx, 1], cmap="gray")
        axes[1].contour(test_results["masks_pred"][case_idx, 1], levels=[0.5], colors=["red"], linewidths=1.5)
        axes[1].set_title("Predicted ES LV mask")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(output_dir / "predicted_ed_es_masks.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(1, config.simpson_discs + 1)
        ax.plot(x, test_results["ed_widths"][case_idx], marker="o", label="ED short-axis widths")
        ax.plot(x, test_results["es_widths"][case_idx], marker="s", label="ES short-axis widths")
        ax.set_xlabel("Disc index (apex → base)")
        ax.set_ylabel("Width (pixels)")
        ax.set_title(f"{config.simpson_discs} short-axis diameters used in Simpson volume estimation")
        ax.legend()
        ax.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(output_dir / "simpson_disc_widths.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        print("Displayed", n_show, label, "studies and plotted their", config.simpson_discs, "disc ED/ES diameter profiles.")

    return {
        "test_results": test_results,
        "seg_dice": seg_dice,
        "seg_iou": seg_iou,
        "mean_per_frame_dice": float(np.mean(per_image_dice)),
        "std_per_frame_dice": float(np.std(per_image_dice)),
        "mean_per_frame_iou": float(np.mean(per_image_iou)),
        "std_per_frame_iou": float(np.std(per_image_iou)),
        "clinical": clinical,
        "soft_pred": soft_pred,
        "hard_pred": hard_pred,
        "valid_hard": valid_hard,
        "volume_diagnostics": volume_diagnostics,
        "soft_ef_mae": soft_ef_mae,
        "hard_ef_mae": hard_ef_mae,
        "hard_ef_rmse": hard_ef_rmse,
        "hard_ef_r2": hard_ef_r2,
        "classification_metrics": classification_metrics,
    }


def save_run_summary(model, model_source, prepared, best_val, metrics, device, config) -> Path:
    output_dir = config.resolved_output_dir
    final_model_path = output_dir / f"best_{config.architecture}_echonet_state_dict.pth"
    torch.save(model.state_dict(), final_model_path)

    test_results = metrics["test_results"]
    valid_hard = metrics["valid_hard"]
    label = "Validation" if config.validation_only else "Test"
    evaluated_split = "val" if config.validation_only else "test"
    summary_lines = [
        "EchoNet-Dynamic LV segmentation / EF experiment summary",
        f"Device: {device}",
        f"Model provenance: {model_source}",
        "Usable studies: "
        f"train={len(prepared['train']['ef'])}, val={len(prepared['val']['ef'])}" + ("; test untouched" if config.validation_only else f", test={len(prepared[evaluated_split]['ef'])}"),
        f"Best validation combined loss: {best_val:.6f}",
        f"{label} global Dice: {metrics['seg_dice']:.6f}",
        f"{label} global IoU: {metrics['seg_iou']:.6f}",
        f"{label} per-frame Dice: {metrics['mean_per_frame_dice']:.6f} ± {metrics['std_per_frame_dice']:.6f}",
        f"{label} per-frame IoU: {metrics['mean_per_frame_iou']:.6f} ± {metrics['std_per_frame_iou']:.6f}",
        f"{label} soft-mask EF MAE (pp): {metrics['soft_ef_mae']:.4f}",
        f"{label} hard-mask EF valid count: {int(valid_hard.sum())}/{len(prepared[evaluated_split]['ef'])}",
        f"Task EF threshold: EF < {config.task_ef_threshold:.1f}%",
        f"EF method: single-view {config.simpson_discs}-disc Simpson approximation from predicted binary LV masks",
        "EDV/ESV units: pixel^3 relative units (no physical pixel spacing in this dataset release)",
    ]
    for mask, counts in metrics["volume_diagnostics"].items():
        summary_lines.append(
            f"{label} {mask}-mask ESV >= EDV: {counts['esv_ge_edv']}/{counts['comparable']} comparable; unavailable: {counts['unavailable']}"
        )
    if valid_hard.sum() > 0:
        summary_lines.append(f"{label} hard-mask EF MAE (pp): {metrics['hard_ef_mae']:.4f}")
    summary_path = output_dir / "run_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print("\n" + "\n".join(summary_lines))
    print("\nSaved output files:")
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            print(f"  {path.name:45s} {path.stat().st_size / (1024 ** 2):8.2f} MB")
    print("\nPython run complete.")
    return summary_path


def save_all_evaluation_artifacts(model, history, prepared, test_loader, test_ds, device, config):
    if config.plots == "on":
        save_training_plots(history, config.resolved_output_dir)
        if config.max_plot_examples > 0:
            save_reference_simpson_demo(prepared, config.simpson_discs, config.resolved_output_dir)
    metrics = evaluate_test_split(model, test_loader, test_ds, device, config)
    if config.plots == "on":
        save_pipeline_flowchart(config.resolved_output_dir)
    return metrics

