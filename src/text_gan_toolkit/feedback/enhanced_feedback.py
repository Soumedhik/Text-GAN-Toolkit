"""Enhanced feedback strategies for text GAN generators."""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F


class EnhancedFeedbackMechanism:
    """Provides differentiable feedback from the discriminator to the generator."""

    def __init__(
        self,
        temperature: float = 0.8,
        quality_diversity_alpha: float = 0.5,
        use_straight_through: bool = True,
        use_multiple_embeddings: bool = True,
        gradient_scaling: float = 1.0,
        num_feedback_samples: int = 5,
    ) -> None:
        self.temperature = temperature
        self.quality_diversity_alpha = quality_diversity_alpha
        self.use_straight_through = use_straight_through
        self.use_multiple_embeddings = use_multiple_embeddings
        self.gradient_scaling = gradient_scaling
        self.num_feedback_samples = num_feedback_samples

    def _gumbel_softmax_sample(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-10) + 1e-10)
        gumbel_logits = (logits + gumbel_noise) / temperature
        return F.softmax(gumbel_logits, dim=-1)

    def _straight_through_sample(self, logits: torch.Tensor) -> torch.Tensor:
        soft_samples = self._gumbel_softmax_sample(logits, self.temperature)
        indices = torch.argmax(soft_samples, dim=-1)
        hard_samples = F.one_hot(indices, num_classes=soft_samples.size(-1)).float()
        return hard_samples - soft_samples.detach() + soft_samples

    def _create_soft_embeddings(self, gumbel_output: torch.Tensor, embedding_matrix: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, vocab_size = gumbel_output.size()
        flat = gumbel_output.view(-1, vocab_size)
        embeddings = torch.matmul(flat, embedding_matrix)
        return embeddings.view(batch_size, seq_len, -1)

    def _multiple_embeddings(
        self, gumbel_output: torch.Tensor, embedding_matrix: torch.Tensor
    ) -> List[torch.Tensor]:
        embeddings: List[torch.Tensor] = []
        for _ in range(self.num_feedback_samples):
            sample = self._gumbel_softmax_sample(
                torch.log(gumbel_output + 1e-10), temperature=self.temperature
            )
            embeddings.append(self._create_soft_embeddings(sample, embedding_matrix))
        return embeddings

    def get_feedback(
        self,
        logits: torch.Tensor,
        embedding_matrix: torch.Tensor,
        discriminator_forward: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_straight_through:
            gumbel_output = self._straight_through_sample(logits)
        else:
            gumbel_output = self._gumbel_softmax_sample(logits, self.temperature)

        soft_embeddings = self._create_soft_embeddings(gumbel_output, embedding_matrix)

        if self.use_multiple_embeddings:
            candidates = self._multiple_embeddings(gumbel_output, embedding_matrix)
            human_scores = [discriminator_forward(emb, attention_mask) for emb in candidates]
            human_score = torch.mean(torch.stack(human_scores), dim=0)
        else:
            human_score = discriminator_forward(soft_embeddings, attention_mask)

        return human_score, soft_embeddings

    def generator_loss(
        self,
        lm_loss: torch.Tensor,
        human_score: torch.Tensor,
        diversity_penalty: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float, float, float]:
        human_loss = -torch.mean(human_score)
        if self.gradient_scaling != 1.0:
            human_loss = human_loss * self.gradient_scaling

        diversity_value = 0.0

        if diversity_penalty is not None:
            diversity_value = float(diversity_penalty.item())
            quality_loss = (1 - self.quality_diversity_alpha) * lm_loss + self.quality_diversity_alpha * human_loss
            combined_loss = quality_loss + diversity_penalty
        else:
            combined_loss = (1 - self.quality_diversity_alpha) * lm_loss + self.quality_diversity_alpha * human_loss

        return (
            combined_loss,
            float(lm_loss.item()),
            float(human_loss.item()),
            diversity_value,
        )

    def diversity_penalty(
        self,
        generated_sequences: Iterable[Iterable[int]],
        tokenizer,
        device: torch.device,
    ) -> torch.Tensor:
        penalties: List[float] = []
        for sequence in generated_sequences:
            text = tokenizer.decode(sequence, skip_special_tokens=True)
            words = text.split()
            if len(words) < 4:
                penalties.append(0.0)
                continue

            ngram_counts: dict[Tuple[str, ...], int] = {}
            repetitions = 0
            for n in (3, 4):
                for i in range(len(words) - n + 1):
                    ngram = tuple(words[i : i + n])
                    ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1
                    if ngram_counts[ngram] > 1:
                        repetitions += 1

            penalty = repetitions / max(1, len(words) - 2)
            penalties.append(penalty)

        return torch.tensor(penalties, device=device).mean() if penalties else torch.tensor(0.0, device=device)
