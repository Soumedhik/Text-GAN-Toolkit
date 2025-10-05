"""Semi-supervised training helpers for text GANs."""

from __future__ import annotations

import random
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


class SemiSupervisedTrainer:
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        tokenizer,
        real_data_loader: DataLoader,
        generator_optimizer: torch.optim.Optimizer,
        discriminator_optimizer: torch.optim.Optimizer,
        device: torch.device,
        mixing_ratio: float = 0.3,
        semi_supervised_interval: int = 2,
        max_length: int = 128,
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.tokenizer = tokenizer
        self.real_data_loader = real_data_loader
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.device = device
        self.mixing_ratio = mixing_ratio
        self.semi_supervised_interval = semi_supervised_interval
        self.max_length = max_length
        self.criterion = nn.CrossEntropyLoss()

    def _random_prompts(self, batch_size: int) -> torch.Tensor:
        return torch.randint(100, 1000, (batch_size, 1), device=self.device)

    def generate_samples(self, batch_size: int) -> torch.Tensor:
        self.generator.eval()
        prompts = self._random_prompts(batch_size)
        with torch.no_grad():
            generated = self.generator.generate(
                prompts,
                max_length=self.max_length,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.8,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return generated

    def _mix_batches(
        self,
        real_batch: Dict[str, torch.Tensor],
        generated_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = real_batch["input_ids"].size(0)
        num_generated = int(batch_size * self.mixing_ratio)

        real_indices = random.sample(range(batch_size), max(batch_size - num_generated, 1))
        real_input = real_batch["input_ids"][real_indices]
        real_mask = real_batch["attention_mask"][real_indices]

        generated_subset = generated_ids[:num_generated]
        generated_mask = (generated_subset != self.tokenizer.pad_token_id).long()

        mixed_input = torch.cat([real_input, generated_subset], dim=0)
        mixed_mask = torch.cat([real_mask, generated_mask], dim=0)
        mixed_labels = mixed_input.clone()

        indices = torch.randperm(mixed_input.size(0))
        return (
            mixed_input[indices],
            mixed_mask[indices],
            mixed_labels[indices],
        )

    def semi_supervised_epoch(self, epoch: int) -> float:
        self.generator.train()
        total_loss = 0.0
        steps = 0

        iterator = tqdm(self.real_data_loader, desc=f"semi-supervised epoch {epoch}")
        for batch in iterator:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            generated_ids = self.generate_samples(batch["input_ids"].size(0))
            mixed_input, mixed_mask, mixed_labels = self._mix_batches(batch, generated_ids)

            self.generator_optimizer.zero_grad()
            outputs = self.generator(
                input_ids=mixed_input,
                attention_mask=mixed_mask,
                labels=mixed_labels,
            )
            loss = outputs.loss if hasattr(outputs, "loss") else self.criterion(outputs, mixed_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)
            self.generator_optimizer.step()

            total_loss += float(loss.item())
            steps += 1
            iterator.set_postfix({"loss": loss.item()})

        return total_loss / max(steps, 1)

    def should_run(self, epoch: int) -> bool:
        return epoch > 0 and epoch % self.semi_supervised_interval == 0
