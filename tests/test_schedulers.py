"""Unit tests for scheduler utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest  # type: ignore[import]


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

torch = pytest.importorskip("torch", reason="PyTorch is required for scheduler tests")

from text_gan_toolkit.schedulers import AdaptiveGANScheduler, CosineWarmupScheduler  # type: ignore[import]


class _ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, x):  # pragma: no cover
        return self.linear(x)


def test_cosine_warmup_scheduler_increases_during_warmup() -> None:
    model = _ToyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = CosineWarmupScheduler(optimizer, warmup_steps=5, total_steps=20)

    lrs = []
    for _ in range(5):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    assert all(lr <= 1e-3 for lr in lrs)
    assert lrs[-1] >= lrs[0]


def test_adaptive_scheduler_updates_learning_rates() -> None:
    model_g = _ToyModel()
    model_d = _ToyModel()
    opt_g = torch.optim.Adam(model_g.parameters(), lr=5e-5)
    opt_d = torch.optim.Adam(model_d.parameters(), lr=1e-4)

    scheduler = AdaptiveGANScheduler(opt_g, opt_d, min_lr=1e-6, max_lr=1e-3, history_window=3)

    gen_lr, disc_lr = scheduler.update(0.9, 0.5)
    assert gen_lr > 0
    assert disc_lr > 0

    gen_lr, disc_lr = scheduler.update(0.1, 0.8)
    assert scheduler.min_lr <= gen_lr <= scheduler.max_lr
    assert scheduler.min_lr <= disc_lr <= scheduler.max_lr
