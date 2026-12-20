"""Paired ED/ES PyTorch dataset and loaders."""

from __future__ import annotations

import random
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class EchoNetPairs(Dataset):
    def __init__(self, split_data, augment: bool = False):
        self.images = split_data["images"]
        self.masks = split_data["masks"]
        self.ef = split_data["ef"]
        self.meta = split_data["meta"].reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.ef)

    def __getitem__(self, idx):
        # uint8 arrays keep the in-memory cache compact; convert to float on access.
        x = self.images[idx].astype(np.float32) / 255.0
        y = self.masks[idx].astype(np.int64)
        if self.augment and random.random() < 0.5:
            x = x[:, :, ::-1].copy()
            y = y[:, :, ::-1].copy()
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.tensor(self.ef[idx], dtype=torch.float32),
        )


def build_dataloaders(prepared: Dict[str, dict], config, device: torch.device):
    train_ds = EchoNetPairs(prepared["train"], augment=True)
    val_ds = EchoNetPairs(prepared["val"], augment=False)
    test_ds = None if config.validation_only else EchoNetPairs(prepared["test"], augment=False)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=pin_memory,
    )
    test_loader = None if test_ds is None else DataLoader(
        test_ds, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=pin_memory,
    )
    x_batch, y_batch, ef_batch = next(iter(train_loader))
    print("Training batch sanity check:")
    print("  Images tensor:", tuple(x_batch.shape), x_batch.dtype,
          f"range={x_batch.min().item():.3f}..{x_batch.max().item():.3f}")
    print("  Masks tensor :", tuple(y_batch.shape), y_batch.dtype,
          f"labels={torch.unique(y_batch).tolist()}")
    print("  EF tensor    :", tuple(ef_batch.shape), ef_batch.dtype,
          f"range={ef_batch.min().item():.1f}..{ef_batch.max().item():.1f}%")
    return (train_ds, val_ds, test_ds), (train_loader, val_loader, test_loader)
