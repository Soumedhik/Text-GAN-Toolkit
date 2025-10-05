"""Model checkpointing helpers for text GAN training."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class TrainingHistory:
    generator_loss: List[float] = field(default_factory=list)
    discriminator_loss: List[float] = field(default_factory=list)
    lm_loss: List[float] = field(default_factory=list)
    human_loss: List[float] = field(default_factory=list)
    perplexity: List[float] = field(default_factory=list)
    human_score: List[float] = field(default_factory=list)
    bleu: List[float] = field(default_factory=list)
    rouge1: List[float] = field(default_factory=list)
    rouge2: List[float] = field(default_factory=list)
    rougeL: List[float] = field(default_factory=list)
    self_bleu: List[float] = field(default_factory=list)

    def to_serializable(self) -> Dict[str, List[float]]:
        return {key: [float(v) for v in getattr(self, key)] for key in self.__dataclass_fields__}

    @classmethod
    def from_file(cls, path: Path) -> "TrainingHistory":
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        history = cls()
        for key, values in payload.items():
            if hasattr(history, key):
                setattr(history, key, [float(v) for v in values])
        return history

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_serializable(), indent=2), encoding="utf-8")


class ModelCheckpointer:
    def __init__(
        self,
        checkpoint_dir: str | Path = "checkpoints",
        save_interval: int = 1,
        max_to_keep: int = 3,
        early_stopping_patience: int = 5,
        early_stopping_metric: str = "human_score",
        early_stopping_mode: str = "max",
        verbose: bool = True,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_interval = save_interval
        self.max_to_keep = max_to_keep
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_metric = early_stopping_metric
        self.early_stopping_mode = early_stopping_mode
        self.verbose = verbose

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.best_metrics: Dict[str, float] = {}
        self.best_epoch: Dict[str, int] = {}
        self.epochs_without_improvement = 0
        self.checkpoint_files: List[Path] = []
        self.training_history = TrainingHistory()

        if self.early_stopping_mode == "min":
            self.best_metrics[self.early_stopping_metric] = float("inf")
        else:
            self.best_metrics[self.early_stopping_metric] = float("-inf")

    def _is_improvement(self, metric: float) -> bool:
        best = self.best_metrics.get(self.early_stopping_metric)
        if self.early_stopping_mode == "min":
            return metric < best
        return metric > best

    def _checkpoint_path(self, epoch: int, is_best: bool) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_best_{self.early_stopping_metric}" if is_best else ""
        name = f"checkpoint_epoch_{epoch}_{timestamp}{suffix}.pt"
        return self.checkpoint_dir / name

    def save_checkpoint(
        self,
        epoch: int,
        generator: torch.nn.Module,
        discriminator: torch.nn.Module,
        generator_optimizer: torch.optim.Optimizer,
        discriminator_optimizer: torch.optim.Optimizer,
        generator_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        discriminator_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        metrics: Dict[str, float],
        is_best: bool = False,
    ) -> None:
        if (epoch % self.save_interval != 0) and not is_best:
            return

        checkpoint_path = self._checkpoint_path(epoch, is_best)
        payload = {
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "generator_optimizer": generator_optimizer.state_dict(),
            "discriminator_optimizer": discriminator_optimizer.state_dict(),
            "generator_scheduler": generator_scheduler.state_dict() if generator_scheduler else None,
            "discriminator_scheduler": discriminator_scheduler.state_dict() if discriminator_scheduler else None,
            "metrics": metrics,
        }
        torch.save(payload, checkpoint_path)
        self.checkpoint_files.append(checkpoint_path)

        if len(self.checkpoint_files) > self.max_to_keep:
            oldest = self.checkpoint_files.pop(0)
            if oldest.exists() and "best" not in oldest.stem:
                oldest.unlink()

        if self.verbose:
            print(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(
        self,
        generator: torch.nn.Module,
        discriminator: torch.nn.Module,
        generator_optimizer: Optional[torch.optim.Optimizer] = None,
        discriminator_optimizer: Optional[torch.optim.Optimizer] = None,
        generator_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        discriminator_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        checkpoint_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[int, Dict[str, float]]:
        if checkpoint_path is None:
            best = list(self.checkpoint_dir.glob(f"*best_{self.early_stopping_metric}*.pt"))
            if best:
                checkpoint_path = max(best, key=os.path.getctime)
            else:
                checkpoints = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
                if not checkpoints:
                    if self.verbose:
                        print("No checkpoints found.")
                    return 0, {}
                checkpoint_path = max(checkpoints, key=os.path.getctime)

        if not checkpoint_path.exists():
            if self.verbose:
                print(f"Checkpoint {checkpoint_path} not found.")
            return 0, {}

        payload = torch.load(checkpoint_path, map_location=device)
        generator.load_state_dict(payload["generator_state_dict"])
        discriminator.load_state_dict(payload["discriminator_state_dict"])

        if generator_optimizer and payload.get("generator_optimizer"):
            generator_optimizer.load_state_dict(payload["generator_optimizer"])
        if discriminator_optimizer and payload.get("discriminator_optimizer"):
            discriminator_optimizer.load_state_dict(payload["discriminator_optimizer"])

        if generator_scheduler and payload.get("generator_scheduler"):
            generator_scheduler.load_state_dict(payload["generator_scheduler"])
        if discriminator_scheduler and payload.get("discriminator_scheduler"):
            discriminator_scheduler.load_state_dict(payload["discriminator_scheduler"])

        if self.verbose:
            print(f"Checkpoint loaded: {checkpoint_path}")

        return payload["epoch"], payload.get("metrics", {})

    def update_metrics(self, epoch: int, metrics: Dict[str, float]) -> Tuple[bool, bool]:
        for key, value in metrics.items():
            if hasattr(self.training_history, key):
                getattr(self.training_history, key).append(float(value))

        is_best = False
        if self.early_stopping_metric in metrics:
            metric_value = metrics[self.early_stopping_metric]
            if self._is_improvement(metric_value):
                self.best_metrics[self.early_stopping_metric] = metric_value
                self.best_epoch[self.early_stopping_metric] = epoch
                self.epochs_without_improvement = 0
                is_best = True
                if self.verbose:
                    print(f"New best {self.early_stopping_metric}: {metric_value:.4f}")
            else:
                self.epochs_without_improvement += 1
                if self.verbose:
                    print(
                        f"No improvement in {self.early_stopping_metric} for {self.epochs_without_improvement} epochs."
                    )

        stop = self.epochs_without_improvement >= self.early_stopping_patience
        if stop and self.verbose:
            print("Early stopping triggered.")

        return stop, is_best

    def save_training_history(self) -> None:
        history_path = self.checkpoint_dir / "training_history.json"
        self.training_history.save(history_path)
        if self.verbose:
            print(f"Training history saved to {history_path}")

    def load_training_history(self) -> TrainingHistory:
        history_path = self.checkpoint_dir / "training_history.json"
        if not history_path.exists():
            if self.verbose:
                print("Training history file not found.")
            return self.training_history
        self.training_history = TrainingHistory.from_file(history_path)
        if self.verbose:
            print(f"Training history loaded from {history_path}")
        return self.training_history
