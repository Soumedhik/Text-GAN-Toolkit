"""MAUVE score helper for comparing human and generated text."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class MAUVEScorer:
    """Approximates the MAUVE divergence using contextual embeddings."""

    def __init__(self, model_name: str = "bert-base-uncased", device: Optional[torch.device] = None) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def _embed(self, text: str) -> np.ndarray:
        with torch.no_grad():
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            outputs = self.model(**encoded)
            return outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]

    def get_embeddings(self, texts: Iterable[str]) -> np.ndarray:
        return np.array([self._embed(text) for text in texts])

    @staticmethod
    def _js_divergence(p_embeddings: np.ndarray, q_embeddings: np.ndarray) -> float:
        p_mean = np.mean(p_embeddings, axis=0)
        q_mean = np.mean(q_embeddings, axis=0)

        p_cov = np.cov(p_embeddings, rowvar=False)
        q_cov = np.cov(q_embeddings, rowvar=False)
        m_cov = (p_cov + q_cov) / 2

        term1 = np.sum(np.square(q_mean - p_mean)) / 2

        p_cov_det = max(np.linalg.det(p_cov), 1e-10)
        q_cov_det = max(np.linalg.det(q_cov), 1e-10)
        m_cov_det = max(np.linalg.det(m_cov), 1e-10)

        term2 = 0.5 * (np.log(m_cov_det / p_cov_det) + np.log(m_cov_det / q_cov_det))
        return term1 + term2

    def score(self, human_texts: Iterable[str], generated_texts: Iterable[str], max_samples: Optional[int] = None) -> float:
        human_list = list(human_texts)
        generated_list = list(generated_texts)

        if max_samples is not None:
            human_list = human_list[:max_samples]
            generated_list = generated_list[:max_samples]

        human_embeddings = self.get_embeddings(human_list)
        generated_embeddings = self.get_embeddings(generated_list)

        js_divergence = self._js_divergence(human_embeddings, generated_embeddings)
        return 1 - min(js_divergence, 1.0)
