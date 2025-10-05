"""Self-BLEU metric for measuring text diversity."""

from __future__ import annotations

from typing import Iterable, Optional

import nltk
import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from tqdm import tqdm


def calculate_self_bleu(
    generated_texts: Iterable[str],
    n_gram: int = 4,
    sample_size: Optional[int] = None,
    progress: bool = False,
) -> dict[str, float]:
    texts = list(generated_texts)
    if not texts:
        return {f"self_bleu_{i}": 0.0 for i in range(1, n_gram + 1)}

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

    tokenized = [nltk.word_tokenize(text.lower()) for text in texts]

    if sample_size and sample_size < len(tokenized):
        indices = np.random.choice(len(tokenized), sample_size, replace=False)
        tokenized = [tokenized[i] for i in indices]

    scores = {f"self_bleu_{i}": 0.0 for i in range(1, n_gram + 1)}
    iterable = tqdm(tokenized, desc="self-BLEU", disable=not progress)
    smoothie = SmoothingFunction().method1

    for i, hypothesis in enumerate(iterable):
        references = [tokenized[j] for j in range(len(tokenized)) if j != i]
        if not references:
            continue

        for n in range(1, n_gram + 1):
            weights = tuple([1.0 / n] * n + [0.0] * (4 - n))
            score = sentence_bleu(references, hypothesis, weights=weights, smoothing_function=smoothie)
            scores[f"self_bleu_{n}"] += score

    for key in scores:
        scores[key] /= len(tokenized)

    return scores
