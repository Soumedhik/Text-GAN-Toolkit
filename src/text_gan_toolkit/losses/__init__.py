"""Loss helpers for adversarial training."""

from .wgan_gp import WGANLoss, compute_gradient_penalty, wasserstein_loss

__all__ = ["WGANLoss", "compute_gradient_penalty", "wasserstein_loss"]
