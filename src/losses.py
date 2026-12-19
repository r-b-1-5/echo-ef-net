"""Compatibility exports for training objectives."""

from .training.objectives import combined_objective, segmentation_losses, soft_simpson_volume

__all__ = ["combined_objective", "segmentation_losses", "soft_simpson_volume"]
