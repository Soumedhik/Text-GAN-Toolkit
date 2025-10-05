"""Relational memory components inspired by RelGAN."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationalMemory(nn.Module):
    def __init__(
        self,
        mem_slots: int = 4,
        head_size: int = 256,
        num_heads: int = 4,
        input_size: int = 768,
        output_size: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mem_slots = mem_slots
        self.head_size = head_size
        self.num_heads = num_heads
        self.input_size = input_size
        self.output_size = output_size
        self.mem_size = self.head_size * self.num_heads

        self.init_memory = nn.Parameter(torch.zeros(1, self.mem_slots, self.mem_size))
        nn.init.xavier_uniform_(self.init_memory)

        self.input_projector = nn.Linear(self.input_size, self.mem_size)
        self.query_projector = nn.Linear(self.mem_size, self.mem_size)
        self.key_projector = nn.Linear(self.mem_size, self.mem_size)
        self.value_projector = nn.Linear(self.mem_size, self.mem_size)
        self.output_projector = nn.Linear(self.mem_size, self.output_size)

        self.layer_norm1 = nn.LayerNorm(self.mem_size)
        self.layer_norm2 = nn.LayerNorm(self.mem_size)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(self.mem_size, self.mem_size * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.mem_size * 4, self.mem_size),
        )

    def _attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        batch_size = query.size(0)
        query = self.query_projector(query).view(batch_size, -1, self.num_heads, self.head_size)
        key = self.key_projector(key).view(batch_size, -1, self.num_heads, self.head_size)
        value = self.value_projector(value).view(batch_size, -1, self.num_heads, self.head_size)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_size)
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, value)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.mem_size)
        return context

    def forward(self, inputs: torch.Tensor, memory: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = inputs.size()
        if memory is None:
            memory = self.init_memory.expand(batch_size, -1, -1)

        projected_inputs = self.input_projector(inputs)
        outputs = []

        for i in range(seq_len):
            current_input = projected_inputs[:, i].unsqueeze(1)
            combined = torch.cat([memory, current_input], dim=1)
            attended = self._attention(combined, combined, combined)

            attended_memory = attended[:, : self.mem_slots]
            attended_input = attended[:, -1].unsqueeze(1)

            memory = self.layer_norm1(memory + self.dropout(attended_memory))
            memory = self.layer_norm2(memory + self.dropout(self.ffn(memory)))

            output = self.output_projector(attended_input.squeeze(1))
            outputs.append(output)

        outputs_tensor = torch.stack(outputs, dim=1)
        return outputs_tensor, memory


class RelGANGenerator(nn.Module):
    def __init__(
        self,
        base_generator: nn.Module,
        embedding_dim: int = 768,
        memory_slots: int = 4,
        num_heads: int = 4,
        head_size: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.base_generator = base_generator
        self.relational_memory = RelationalMemory(
            mem_slots=memory_slots,
            head_size=head_size,
            num_heads=num_heads,
            input_size=embedding_dim,
            output_size=embedding_dim,
            dropout=dropout,
        )
        self.projection = nn.Linear(embedding_dim * 2, embedding_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        embeddings = self.base_generator.gpt.transformer.wte(input_ids)
        memory_output, _ = self.relational_memory(embeddings)
        enhanced = torch.cat([embeddings, memory_output], dim=-1)
        enhanced = self.projection(enhanced)

        return self.base_generator.gpt(
            inputs_embeds=enhanced,
            attention_mask=attention_mask,
            labels=labels,
        )

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_length: int = 100,
        **generate_kwargs,
    ):
        return self.base_generator.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            **generate_kwargs,
        )
