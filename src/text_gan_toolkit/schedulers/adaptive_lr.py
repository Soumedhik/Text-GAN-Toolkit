"""Adaptive learning rate schedulers for text GAN training."""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch.optim.lr_scheduler import _LRScheduler


class CosineWarmupScheduler(_LRScheduler):
    """Cosine learning-rate scheduler with linear warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-7,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        if self.last_epoch < self.warmup_steps:
            warmup_ratio = max(self.last_epoch, 1) / max(self.warmup_steps, 1)
            return [base_lr * warmup_ratio for base_lr in self.base_lrs]

        progress = (self.last_epoch - self.warmup_steps) / max(
            self.total_steps - self.warmup_steps, 1
        )
        progress = min(1.0, progress)
        cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
        return [self.min_lr + (base_lr - self.min_lr) * cosine_factor for base_lr in self.base_lrs]


class AdaptiveGANScheduler:
    """Adaptive generator/discriminator learning-rate controller."""

    def __init__(
        self,
        generator_optimizer: torch.optim.Optimizer,
        discriminator_optimizer: torch.optim.Optimizer,
        initial_gen_lr: float = 5e-5,
        initial_disc_lr: float = 1e-4,
        min_lr: float = 1e-7,
        max_lr: float = 1e-3,
        adjustment_factor: float = 0.1,
        balance_threshold: float = 0.3,
        history_window: int = 10,
    ) -> None:
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.initial_gen_lr = initial_gen_lr
        self.initial_disc_lr = initial_disc_lr
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.adjustment_factor = adjustment_factor
        self.balance_threshold = balance_threshold
        self.window_size = history_window

        self._gen_history: list[float] = []
        self._disc_history: list[float] = []

        self._set_lr(self.generator_optimizer, initial_gen_lr)
        self._set_lr(self.discriminator_optimizer, initial_disc_lr)

    @staticmethod
    def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

    @staticmethod
    def _get_lr(optimizer: torch.optim.Optimizer) -> float:
        return optimizer.param_groups[0]["lr"]

    def update(self, gen_loss: float, disc_loss: float) -> Tuple[float, float]:
        self._gen_history.append(gen_loss)
        self._disc_history.append(disc_loss)

        if len(self._gen_history) < self.window_size:
            return self._get_lr(self.generator_optimizer), self._get_lr(self.discriminator_optimizer)

        self._gen_history = self._gen_history[-self.window_size :]
        self._disc_history = self._disc_history[-self.window_size :]

        avg_gen = sum(self._gen_history) / len(self._gen_history)
        avg_disc = sum(self._disc_history) / len(self._disc_history)

        if avg_gen > 0 and avg_disc > 0:
            ratio = avg_gen / avg_disc
            gen_lr = self._get_lr(self.generator_optimizer)
            disc_lr = self._get_lr(self.discriminator_optimizer)

            if ratio > 1 + self.balance_threshold:
                new_disc_lr = max(self.min_lr, disc_lr * (1 - self.adjustment_factor))
                self._set_lr(self.discriminator_optimizer, new_disc_lr)
            elif ratio < 1 - self.balance_threshold:
                new_gen_lr = max(self.min_lr, gen_lr * (1 - self.adjustment_factor))
                self._set_lr(self.generator_optimizer, new_gen_lr)
            elif avg_gen < 0.5 and avg_disc < 0.5:
                new_gen_lr = min(self.max_lr, gen_lr * (1 + self.adjustment_factor * 0.5))
                new_disc_lr = min(self.max_lr, disc_lr * (1 + self.adjustment_factor * 0.5))
                self._set_lr(self.generator_optimizer, new_gen_lr)
                self._set_lr(self.discriminator_optimizer, new_disc_lr)

        return self._get_lr(self.generator_optimizer), self._get_lr(self.discriminator_optimizer)
