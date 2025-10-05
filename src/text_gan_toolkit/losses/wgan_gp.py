"""Loss utilities for Wasserstein GAN with gradient penalty."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.autograd as autograd
import torch.nn as nn


def compute_gradient_penalty(
    discriminator: nn.Module,
    real_samples: torch.Tensor,
    fake_samples: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    alpha = torch.rand(real_samples.size(0), 1, 1, device=device)
    interpolates = alpha * real_samples + (1 - alpha) * fake_samples
    interpolates = interpolates.requires_grad_(True)

    d_interpolates = discriminator(interpolates)

    gradients = autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates, device=device),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


def wasserstein_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return -torch.mean(y_pred * y_true)


class WGANLoss:
    """Encapsulates discriminator and generator loss helpers for WGAN-GP."""

    def __init__(self, lambda_gp: float = 10.0) -> None:
        self.lambda_gp = lambda_gp

    def discriminator_loss(
        self,
        discriminator: nn.Module,
        real_samples: torch.Tensor,
        fake_samples: torch.Tensor,
        real_masks: torch.Tensor,
        fake_masks: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        real_pred = discriminator(real_samples, real_masks)
        fake_pred = discriminator(fake_samples, fake_masks)

        real_target = torch.ones_like(real_pred, device=device)
        fake_target = -torch.ones_like(fake_pred, device=device)

        real_loss = wasserstein_loss(real_pred, real_target)
        fake_loss = wasserstein_loss(fake_pred, fake_target)

        gp = compute_gradient_penalty(discriminator, real_samples, fake_samples, device)
        d_loss = real_loss + fake_loss + self.lambda_gp * gp

        return d_loss, real_loss, fake_loss, gp

    @staticmethod
    def generator_loss(discriminator_output: torch.Tensor) -> torch.Tensor:
        return -torch.mean(discriminator_output)
