"""Configuration and command-line arguments for EchoNet U-Net."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import torch

from .beat_selection import BeatSettings

BEAT_FIELDS = tuple(field.name for field in fields(BeatSettings))


@dataclass
class RunConfig:
    """Runtime settings. Defaults match the listed original notebook."""

    data_root: Optional[str] = None
    output_dir: Optional[str] = None
    train_limit: Optional[int] = None
    val_limit: Optional[int] = None
    test_limit: Optional[int] = None
    validation_only: bool = False
    progress: str = "auto"
    plots: str = "on"
    max_plot_examples: int = 5
    architecture: str = "local_unet"
    training_mode: str = "paired"
    ef_method: Optional[str] = None
    direct_loss_weight: float = 1.0
    max_video_frames: Optional[int] = None
    video_pair_selection: str = "first"
    timing_supervision: bool = False
    timing_window_frames: int = 3
    timing_loss_weight: float = 1.0
    smoothing_seconds: float = BeatSettings.smoothing_seconds
    min_separation_seconds: float = BeatSettings.min_separation_seconds
    min_prominence: float = BeatSettings.min_prominence
    min_ed_es_seconds: float = BeatSettings.min_ed_es_seconds
    max_ed_es_seconds: float = BeatSettings.max_ed_es_seconds
    model_repo: Optional[str] = None
    paired_init_checkpoint: Optional[str] = None
    seed: int = 42
    image_size: int = 112
    batch_size: int = 8
    epochs: int = 50
    early_stopping: bool = False
    early_stopping_patience: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 0
    use_amp: Optional[bool] = None
    simpson_discs: int = 20
    ef_loss_weight: float = 1.0
    task_ef_threshold: float = 50.0

    def __post_init__(self) -> None:
        if self.ef_method is None:
            self.ef_method = "both" if self.training_mode == "two_stage" else "simpson"
        if self.use_amp is None:
            self.use_amp = torch.cuda.is_available()
        if self.output_dir is None:
            default_output = (
                Path("/kaggle/working/echonet_results")
                if Path("/kaggle/working").exists()
                else Path.cwd() / "echonet_results"
            )
            self.output_dir = str(default_output)
        self.validate()

    def validate(self) -> None:
        if self.training_mode not in ("paired", "single_frame", "two_stage"):
            raise ValueError("training_mode must be paired, single_frame or two_stage")
        if self.training_mode != "paired" and (self.architecture != "local_unet" or self.model_repo is not None):
            raise ValueError(f"{self.training_mode} training requires local_unet and no model_repo")
        if self.ef_method not in ("simpson", "direct", "both"):
            raise ValueError("ef_method must be simpson, direct or both")
        if self.training_mode != "two_stage" and self.ef_method != "simpson":
            raise ValueError("direct and both require two_stage training")
        if not math.isfinite(self.direct_loss_weight) or self.direct_loss_weight <= 0:
            raise ValueError("direct_loss_weight must be finite and positive")
        if self.video_pair_selection not in ("first", "mean", "closest"):
            raise ValueError("video_pair_selection must be first, mean or closest")
        if self.max_video_frames is not None and self.max_video_frames <= 0:
            raise ValueError("max_video_frames must be positive or None")
        if not isinstance(self.timing_supervision, bool):
            raise ValueError("timing_supervision must be boolean")
        if self.timing_supervision and self.training_mode == "paired":
            raise ValueError("timing_supervision requires single_frame or two_stage")
        if isinstance(self.timing_window_frames, bool) or not isinstance(self.timing_window_frames, int) or self.timing_window_frames < 1:
            raise ValueError("timing_window_frames must be a positive integer")
        if not math.isfinite(self.timing_loss_weight) or self.timing_loss_weight <= 0:
            raise ValueError("timing_loss_weight must be finite and positive")
        self.beat_settings.validate()
        if self.paired_init_checkpoint is not None and self.training_mode != "single_frame":
            raise ValueError("paired_init_checkpoint requires single_frame training")
        if self.progress not in ("auto", "on", "off") or self.plots not in ("on", "off") or self.max_plot_examples < 0:
            raise ValueError("invalid progress or plot settings")
        if self.architecture not in ("local_unet", "milesial_unet", "unet_plus_plus", "nnunet_2d", "deeplabv3_plus"):
            raise ValueError("unsupported architecture")
        for name in ("train_limit", "val_limit", "test_limit"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0 or None, got {value}")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if not isinstance(self.early_stopping, bool):
            raise ValueError("early_stopping must be a boolean")
        if isinstance(self.early_stopping_patience, bool) or not isinstance(self.early_stopping_patience, int) or self.early_stopping_patience <= 0:
            raise ValueError("early_stopping_patience must be a positive integer")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.simpson_discs <= 0:
            raise ValueError("simpson_discs must be positive")

    @property
    def beat_settings(self) -> BeatSettings:
        return BeatSettings(**{key: getattr(self, key) for key in BEAT_FIELDS})

    @property
    def resolved_output_dir(self) -> Path:
        path = Path(self.output_dir).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate the EchoNet-Dynamic U-Net model for paired ED/ES "
            "LV segmentation and Simpson EF estimation."
        )
    )
    parser.add_argument("--config", type=str, help="JSON or YAML experiment settings; CLI options override these values.")
    parser.add_argument("--data-root", type=str, default=None,
                        help="Folder containing FileList.csv, VolumeTracings.csv, and Videos/. "
                             "When omitted, Kaggle/Colab/current-directory discovery is used.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Where checkpoints, metrics, CSV files, and plots are saved.")
    parser.add_argument("--train-limit", type=int, default=None,
                        help="Maximum training studies sampled from the official train split; default: all.")
    parser.add_argument("--val-limit", type=int, default=None,
                        help="Maximum validation studies sampled from the official validation split; default: all.")
    parser.add_argument("--test-limit", type=int, default=None,
                        help="Maximum test studies sampled from the official test split; default: all.")
    parser.add_argument("--validation-only", action=argparse.BooleanOptionalAction, default=False, help="Train and evaluate validation only; do not evaluate test studies.")
    parser.add_argument("--progress", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--plots", choices=("on", "off"), default="on")
    parser.add_argument("--max-plot-examples", type=int, default=5)
    parser.add_argument("--architecture", choices=("local_unet", "milesial_unet", "unet_plus_plus", "nnunet_2d", "deeplabv3_plus"), default="local_unet")
    parser.add_argument("--training-mode", choices=("paired", "single_frame", "two_stage"), default="paired",
                        help="Train a paired model, a frame segmenter, or both from scratch with video evaluation.")
    parser.add_argument("--ef-method", choices=("simpson", "direct", "both"),
                        help="Two-stage paired outputs. Default both requires EDV and ESV in FileList.")
    parser.add_argument("--direct-loss-weight", type=float, default=1.0,
                        help="Weight of the regression objective when ef_method is both.")
    parser.add_argument("--max-video-frames", type=int, help="Decode this many frames per evaluation video (default all).")
    parser.add_argument("--video-pair-selection", choices=("first", "mean", "closest"), default="first",
                        help="Video study estimate: first pair, mean across pairs, or pair closest to annotated phases.")
    parser.add_argument("--timing-supervision", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--timing-window-frames", type=int, default=3)
    parser.add_argument("--timing-loss-weight", type=float, default=1.0)
    for name in BEAT_FIELDS:
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(BeatSettings, name))
    parser.add_argument("--model-repo", help="Clean Git checkout for milesial_unet")
    parser.add_argument("--paired-init-checkpoint", help="Paired local U-Net checkpoint to initialize single-frame training; omit for scratch training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=False,
                        help="Stop after consecutive epochs without validation loss improvement.")
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers; 0 is the notebook/Kaggle default.")
    parser.add_argument("--disable-amp", action="store_true",
                        help="Disable CUDA automatic mixed precision.")
    parser.add_argument("--simpson-discs", type=int, default=20)
    parser.add_argument("--ef-loss-weight", type=float, default=1.0)
    parser.add_argument("--task-ef-threshold", type=float, default=50.0)
    return parser


def load_config_settings(path: str | Path) -> dict:
    """Read a flat experiment configuration from JSON or safe YAML."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml
            settings = yaml.safe_load(stream)
        elif path.suffix.lower() == ".json":
            settings = json.load(stream)
        else:
            raise ValueError("config extension must be .json, .yaml or .yml")
    if not isinstance(settings, dict):
        raise ValueError("config must contain a mapping")
    return settings


def config_from_args(args: Optional[list[str]] = None) -> RunConfig:
    parser = build_arg_parser()
    initial, _ = parser.parse_known_args(args=args)
    config_args = []
    if initial.config:
        try:
            settings = load_config_settings(initial.config)
        except ValueError as exc:
            parser.error(str(exc))
        actions = {action.dest: action for action in parser._actions if action.dest not in {"help", "config"}}
        for name, value in settings.items():
            if name not in actions:
                parser.error(f"unknown config setting: {name}")
            action = actions[name]
            if isinstance(action, (argparse._StoreTrueAction, argparse.BooleanOptionalAction)):
                if not isinstance(value, bool):
                    parser.error(f"{name} must be a boolean")
                if value:
                    config_args.append(action.option_strings[0])
            elif value is not None:
                if isinstance(value, (dict, list, bool)):
                    parser.error(f"invalid value for {name}")
                config_args.extend([action.option_strings[0], str(value)])
    import sys
    parsed = parser.parse_args(config_args + (sys.argv[1:] if args is None else args))
    return RunConfig(
        data_root=parsed.data_root,
        output_dir=parsed.output_dir,
        train_limit=parsed.train_limit,
        val_limit=parsed.val_limit,
        test_limit=parsed.test_limit,
        validation_only=parsed.validation_only,
        progress=parsed.progress,
        plots=parsed.plots,
        max_plot_examples=parsed.max_plot_examples,
        architecture=parsed.architecture,
        training_mode=parsed.training_mode,
        ef_method=parsed.ef_method,
        direct_loss_weight=parsed.direct_loss_weight,
        max_video_frames=parsed.max_video_frames,
        video_pair_selection=parsed.video_pair_selection,
        timing_supervision=parsed.timing_supervision,
        timing_window_frames=parsed.timing_window_frames,
        timing_loss_weight=parsed.timing_loss_weight,
        **{key: getattr(parsed, key) for key in BEAT_FIELDS},
        model_repo=parsed.model_repo,
        paired_init_checkpoint=parsed.paired_init_checkpoint,
        seed=parsed.seed,
        image_size=parsed.image_size,
        batch_size=parsed.batch_size,
        epochs=parsed.epochs,
        early_stopping=parsed.early_stopping,
        early_stopping_patience=parsed.early_stopping_patience,
        learning_rate=parsed.learning_rate,
        weight_decay=parsed.weight_decay,
        num_workers=parsed.num_workers,
        use_amp=(torch.cuda.is_available() and not parsed.disable_amp),
        simpson_discs=parsed.simpson_discs,
        ef_loss_weight=parsed.ef_loss_weight,
        task_ef_threshold=parsed.task_ef_threshold,
    )
