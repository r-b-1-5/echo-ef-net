"""Independent-frame segmentation training on the selected annotated ED/ES frames."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import random
import subprocess
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..data import prepare_splits
from ..data.pairs import EchoNetPairs
from ..models.unet import LocalUNet
from ..progress import progress
from ..utils import get_device, print_environment, save_training_pair_example, seed_everything


class SingleFrameDataset(Dataset):
    """Expose both frames of every prepared study without crossing split boundaries."""

    def __init__(self, split_data, augment=False):
        self.images = split_data["images"]
        self.masks = split_data["masks"]
        self.augment = augment
        rows = []
        for _, study in split_data["meta"].iterrows():
            for phase in ("ED", "ES"):
                rows.append({"FileName": study.get("FileName", study["key"]), "key": study["key"],
                             "split": study["split"], "phase": phase,
                             "frame": int(study[f"{phase}_frame"])})
        self.meta = pd.DataFrame(rows)

    def __len__(self):
        return len(self.images) * 2

    def __getitem__(self, index):
        study, phase = divmod(index, 2)
        image = self.images[study, phase].astype(np.float32) / 255.0
        mask = self.masks[study, phase].astype(np.int64)
        if self.augment and random.random() < 0.5:
            image = image[:, ::-1].copy()
            mask = mask[:, ::-1].copy()
        return torch.from_numpy(image[None]), torch.from_numpy(mask)



class TimingFrameDataset(SingleFrameDataset):
    """Annotated frames plus nearby video frames from the same official split."""

    def __init__(self, split_data, image_size, window, augment=False):
        super().__init__(split_data, augment=False)
        self.studies = split_data["meta"].reset_index(drop=True)
        self.image_size, self.window, self.clip_augment = image_size, window, augment

    def __getitem__(self, index):
        from ..data.sources import read_gray_frame
        image, mask = super().__getitem__(index)
        study_index, phase = divmod(index, 2)
        study = self.studies.iloc[study_index]
        center = int(study[("ED_frame", "ES_frame")[phase]])
        other = int(study[("ES_frame", "ED_frame")[phase]])
        cap = cv2.VideoCapture(str(study["video_path"]))
        neighbors, status = [], []
        for target in (center - self.window, center + self.window):
            # Do not enforce an extremum across the opposite annotated phase.
            if target < 0:
                frame, code = None, 1  # outside video
            elif min(center, target) <= other <= max(center, target):
                frame, code = None, 2  # opposite phase intervenes
            else:
                frame = read_gray_frame(cap, target, self.image_size) if cap.isOpened() else None
                code = 0 if frame is not None else 3  # unavailable / decode failure
            neighbors.append(torch.from_numpy(frame.astype(np.float32) / 255.0).unsqueeze(0)
                             if frame is not None else torch.zeros_like(image))
            status.append(code)
        cap.release()
        neighbors = torch.stack(neighbors)
        if self.clip_augment and random.random() < 0.5:
            image, mask, neighbors = image.flip(-1), mask.flip(-1), neighbors.flip(-1)
        return image, mask, neighbors, torch.tensor(status), phase


def timing_extremum_loss(center_logits, neighbor_logits, status, phase, margin=0.01):
    """Hinge loss on normalized soft LV area, computed only for decoded neighbors."""
    centers = center_logits.float().softmax(1)[:, 1].mean(dim=(1, 2))
    valid = status == 0
    if not valid.any():
        return centers.sum() * 0
    areas = neighbor_logits.float().softmax(1)[:, 1].mean(dim=(1, 2))
    direction = (1 - 2 * phase.float()).unsqueeze(1).expand_as(status)[valid]
    return F.relu(margin - direction * (centers.unsqueeze(1).expand_as(status)[valid] - areas)).mean()


def single_frame_loss(logits, masks):
    ce = F.cross_entropy(logits, masks)
    foreground = logits.softmax(dim=1)[:, 1]
    target = (masks == 1).float()
    intersection = (foreground * target).sum(dim=(1, 2))
    dice = (2 * intersection + 1) / (foreground.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1)
    return ce + 1 - dice.mean(), ce, dice.mean()


def build_single_frame_model(device, image_size):
    source = Path(__file__).resolve().parents[1] / "models" / "unet.py"
    provenance = {"architecture": "local_unet", "source": "src/models/unet.py",
                  "revision": None, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "contract": "single_frame", "input_channels": 1, "output_classes": 2}
    model = LocalUNet(n_channels=1, n_classes=2, bilinear=True).to(device)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 1, image_size, image_size, device=device))
    if tuple(output.shape) != (1, 2, image_size, image_size):
        raise RuntimeError(f"Unexpected single-frame model output: {tuple(output.shape)}")
    return model, provenance


def restore_single_frame_checkpoint(model, path, device, provenance, image_size):
    checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("model_provenance") != provenance or checkpoint.get("image_size") != image_size:
        raise ValueError("single-frame checkpoint model provenance or image size does not match")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint


def initialize_from_paired_checkpoint(model, path, image_size):
    """Transfer a paired local U-Net to the single-frame model, without optimizer state."""
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("paired initialization requires a full checkpoint")
    provenance = checkpoint.get("model_provenance")
    source = (Path(__file__).resolve().parents[1] / "models" / "unet.py").read_bytes().replace(b"\r\n", b"\n")
    source_hashes = {hashlib.sha256(source).hexdigest(),
                     hashlib.sha256(source.replace(b"\n", b"\r\n")).hexdigest()}
    if (not isinstance(provenance, dict) or provenance.get("architecture") != "local_unet"
            or provenance.get("source") != "src/models/unet.py"
            or provenance.get("sha256") not in source_hashes
            or provenance.get("contract") == "single_frame"):
        raise ValueError("paired checkpoint must use the matching local U-Net source")
    recorded_size = checkpoint.get("image_size")
    if recorded_size is not None and (not isinstance(recorded_size, int) or isinstance(recorded_size, bool) or recorded_size <= 0):
        raise ValueError("paired checkpoint image size must be a positive integer")
    if recorded_size is not None and recorded_size != image_size:
        raise ValueError("paired checkpoint image size does not match training image size")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("paired initialization requires a full checkpoint with model_state_dict")
    first, head_weight, head_bias = "inc.double_conv.0.weight", "outc.conv.weight", "outc.conv.bias"
    target = model.state_dict()
    if (set(state) != set(target) or any(not isinstance(value, torch.Tensor) for value in state.values())
            or state[first].shape != (64, 2, 3, 3)
            or state[head_weight].shape != (4, 64, 1, 1) or state[head_bias].shape != (4,)):
        raise ValueError("paired checkpoint has incompatible model tensors")
    transferred = dict(state)
    transferred[first] = state[first].sum(dim=1, keepdim=True)
    transferred[head_weight] = (state[head_weight][:2] + state[head_weight][2:]) / 2
    transferred[head_bias] = (state[head_bias][:2] + state[head_bias][2:]) / 2
    try:
        model.load_state_dict(transferred, strict=True)
    except RuntimeError as exc:
        raise ValueError("paired checkpoint has incompatible model tensors") from exc
    return {"method": "paired_local_unet", "checkpoint": str(path), "sha256": digest.hexdigest(),
            "source_provenance": provenance, "source_epoch": checkpoint.get("epoch"),
            "source_image_size": recorded_size,
            "source_image_size_status": "matched" if recorded_size is not None else "unknown",
            "mapping": "sum ED/ES input kernels; average ED/ES class head weights and biases; copy remaining tensors"}


def _epoch(model, loader, device, config, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    sums = np.zeros(4 if config.timing_supervision else 3)
    status_counts = np.zeros(4, dtype=int)
    count = 0
    with torch.set_grad_enabled(training):
        for batch in progress(loader, config.progress, desc="Train frames" if training else "Validation frames", leave=False):
            images, masks = batch[:2]
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=config.use_amp):
                logits = model(images)
            loss, ce, dice = single_frame_loss(logits.float(), masks)
            if config.timing_supervision:
                neighbors, status, phase = batch[2:]
                for code in range(4):
                    status_counts[code] += int((status == code).sum())
                status, phase = status.to(device), phase.to(device)
                if (status == 0).any():
                    with torch.cuda.amp.autocast(enabled=config.use_amp):
                        neighbor_logits = model(neighbors.to(device)[status == 0])
                    timing_loss = timing_extremum_loss(logits, neighbor_logits, status, phase)
                else:
                    timing_loss = logits.sum() * 0
                loss = loss + config.timing_loss_weight * timing_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite single-frame segmentation loss")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            n = len(images)
            values = [loss.item(), ce.item(), dice.item()]
            if config.timing_supervision:
                values.append(timing_loss.item())
            sums += n * np.asarray(values)
            count += n
    if not count:
        raise ValueError("No single-frame examples available")
    if config.timing_supervision:
        loader.dataset.timing_counts = dict(zip(("usable", "negative_index", "opposite_phase", "unavailable_or_decode"), map(int, status_counts)))
        print("Timing neighbors:", loader.dataset.timing_counts)
        if not status_counts[0]:
            raise ValueError("No usable timing neighbors in split")
    return sums / count


def _project_revision():
    try:
        root = Path(__file__).resolve().parents[2]
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return {"revision": revision, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None}


def _evaluate(model, dataset, loader, device, config, split, output):
    rows, intersection, predicted, actual = [], 0, 0, 0
    model.eval()
    with torch.no_grad():
        offset = 0
        for images, masks in progress(loader, config.progress, desc=f"Evaluate {split} frames", leave=False):
            predictions = model(images.to(device)).argmax(dim=1).cpu().numpy().astype(bool)
            targets = masks.numpy().astype(bool)
            for pred, target in zip(predictions, targets):
                inter = int((pred & target).sum())
                npred, ntrue = int(pred.sum()), int(target.sum())
                union = npred + ntrue - inter
                dice = (2 * inter / (npred + ntrue)) if npred + ntrue else 1.0
                iou = inter / union if union else 1.0
                row = dataset.meta.iloc[offset].to_dict()
                row.update(dice=dice, iou=iou, predicted_area_px=npred, reference_area_px=ntrue)
                rows.append(row)
                intersection += inter
                predicted += npred
                actual += ntrue
                offset += 1
    table = pd.DataFrame(rows)
    table.to_csv(output / f"{split}_predictions.csv", index=False)
    union = predicted + actual - intersection
    metrics = {"frames": len(table), "global_dice": 2 * intersection / (predicted + actual) if predicted + actual else 1.0,
               "global_iou": intersection / union if union else 1.0,
               "mean_frame_dice": float(table.dice.mean()), "std_frame_dice": float(table.dice.std(ddof=0)),
               "mean_frame_iou": float(table.iou.mean()), "std_frame_iou": float(table.iou.std(ddof=0))}
    return metrics


def _plots(model, eval_ds, device, history, config, output):
    if config.plots != "on":
        return
    fig, ax = plt.subplots()
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="validation")
    ax.set(xlabel="Epoch (zero-based)", ylabel="Training objective", title="Single-frame training")
    ax.legend()
    fig.savefig(output / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    if config.timing_supervision:
        fig, ax = plt.subplots()
        ax.plot(history["train_timing"], label="train")
        ax.plot(history["val_timing"], label="validation")
        ax.set(xlabel="Epoch (zero-based)", ylabel="Timing surrogate loss", title="Local area ranking")
        ax.legend()
        fig.savefig(output / "timing_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    model.eval()
    for index in range(min(config.max_plot_examples, len(eval_ds))):
        image, mask = eval_ds[index]
        with torch.no_grad():
            pred = model(image.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        for ax, overlay, title in zip(axes, (None, mask.numpy(), pred), ("Frame", "Reference", "Prediction")):
            ax.imshow(image[0], cmap="gray")
            if overlay is not None and overlay.any() and not overlay.all():
                ax.contour(overlay, levels=[0.5], colors=["lime"])
            ax.set_title(title)
            ax.axis("off")
        meta = eval_ds.meta.iloc[index]
        fig.suptitle(f"{meta['key']} {meta['phase']} frame {meta['frame']}")
        fig.savefig(output / f"frame_example_{index + 1}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def run_single_frame(config, prepared=None):
    from .early_stopping import EarlyStopping
    output = config.resolved_output_dir
    seed_everything(config.seed)
    device = get_device()
    print_environment(config, device)
    model, provenance = build_single_frame_model(device, config.image_size)
    initialization = (initialize_from_paired_checkpoint(model, config.paired_init_checkpoint, config.image_size)
                      if config.paired_init_checkpoint else "scratch")
    print("Initialization:", initialization)
    if prepared is None:
        prepared = prepare_splits(config)
    if config.plots == "on" and config.max_plot_examples > 0:
        save_training_pair_example(EchoNetPairs(prepared["train"]), output)
    names = ["train", "val"] + ([] if config.validation_only else ["test"])
    datasets = {name: SingleFrameDataset(prepared[name], augment=(name == "train")) for name in names}
    training_datasets = dict(datasets)
    if config.timing_supervision:
        for name in ("train", "val"):
            training_datasets[name] = TimingFrameDataset(prepared[name], config.image_size, config.timing_window_frames, augment=(name == "train"))
    loaders = {name: DataLoader(training_datasets[name], batch_size=config.batch_size, shuffle=(name == "train"),
                               num_workers=config.num_workers, pin_memory=(device.type == "cuda")) for name in names}
    for name in names:
        print(f"{name}: {len(prepared[name]['ef'])} usable studies, {len(datasets[name])} frames")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.cuda.amp.GradScaler(enabled=config.use_amp)
    history = {"train_loss": [], "val_loss": [], "train_ce": [], "val_ce": [], "train_dice": [], "val_dice": [], "lr": []}
    if config.timing_supervision:
        history.update(train_timing=[], val_timing=[], train_timing_coverage=[], val_timing_coverage=[])
    best = float("inf")
    early_stopping = EarlyStopping(config.early_stopping, config.early_stopping_patience)
    checkpoint_path = output / "best_single_frame_local_unet_echonet.pth"
    revision = _project_revision()
    for epoch in range(1, config.epochs + 1):
        train = _epoch(model, loaders["train"], device, config, optimizer, scaler)
        val = _epoch(model, loaders["val"], device, config)
        if config.timing_supervision:
            history["train_timing_coverage"].append(loaders["train"].dataset.timing_counts)
            history["val_timing_coverage"].append(loaders["val"].dataset.timing_counts)
            print(f"Timing loss: train={train[3]:.4f}, val={val[3]:.4f}")
        should_stop = early_stopping.update(val[0])
        scheduler.step(val[0])
        for name, values in (("train", train), ("val", val)):
            for metric, value in zip(("loss", "ce", "dice", "timing"), values):
                history[f"{name}_{metric}"].append(float(value))
        history["lr"].append(optimizer.param_groups[0]["lr"])
        print(f"Epoch {epoch}/{config.epochs}: train loss={train[0]:.4f}, val loss={val[0]:.4f}, val soft Dice={val[2]:.4f}")
        if val[0] < best:
            best = float(val[0])
            torch.save({"model_provenance": provenance, "initialization": initialization, "image_size": config.image_size,
                        "config": asdict(config), "project_revision": revision, "epoch": epoch,
                        "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_total": best, "history": history}, checkpoint_path)
        if should_stop:
            print(f"Early stopping after epoch {epoch}: validation loss did not improve for {config.early_stopping_patience} epochs.")
            break
    restore_single_frame_checkpoint(model, checkpoint_path, device, provenance, config.image_size)
    torch.save(model.state_dict(), output / "best_single_frame_local_unet_echonet_state_dict.pth")
    split = "validation" if config.validation_only else "test"
    key = "val" if config.validation_only else "test"
    evaluation_loader = DataLoader(datasets[key], batch_size=config.batch_size, shuffle=False,
                                   num_workers=config.num_workers, pin_memory=(device.type == "cuda"))
    metrics = _evaluate(model, datasets[key], evaluation_loader, device, config, split, output)
    _plots(model, datasets[key], device, history, config, output)
    summary = {"training_mode": "single_frame", "initialization": initialization, "model_provenance": provenance,
               "project_revision": revision, "config": asdict(config), "checkpoint": str(checkpoint_path),
               "best_validation_loss": best, "usable_studies": {name: len(prepared[name]["ef"]) for name in names},
               "usable_frames": {name: len(datasets[name]) for name in names}, "evaluated_split": split,
               "timing_history": ({key: value for key, value in history.items() if "timing" in key} if config.timing_supervision else None),
               "segmentation_metrics": metrics, "note": "Validation evaluation also selects the checkpoint." if config.validation_only else "Test evaluation after validation checkpoint selection."}
    (output / "run_summary.txt").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return model, metrics
