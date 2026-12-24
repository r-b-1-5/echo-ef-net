"""Validation-loss stopping shared by paired and single-frame training."""

import math


class EarlyStopping:
    def __init__(self, enabled: bool, patience: int):
        self.enabled = enabled
        self.patience = patience
        self.best = float("inf")
        self.bad_epochs = 0

    def update(self, loss: float) -> bool:
        if not math.isfinite(loss):
            raise ValueError("Validation loss must be finite")
        if loss < self.best:
            self.best = loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.enabled and self.bad_epochs >= self.patience
