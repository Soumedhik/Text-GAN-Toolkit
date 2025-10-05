"""Unit tests for metric helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest  # type: ignore[import]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

nltk = pytest.importorskip("nltk", reason="NLTK is required for metric tests")

from text_gan_toolkit.metrics import calculate_self_bleu  # type: ignore[import]


def test_calculate_self_bleu_returns_expected_keys() -> None:
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast dark fox leaps above a sleepy canine.",
        "Lorem ipsum dolor sit amet consectetur adipiscing elit.",
    ]
    scores = calculate_self_bleu(corpus, n_gram=3, progress=False)
    assert set(scores.keys()) == {"self_bleu_1", "self_bleu_2", "self_bleu_3"}


def test_calculate_self_bleu_handles_empty_input() -> None:
    scores = calculate_self_bleu([], n_gram=2)
    assert scores == {"self_bleu_1": 0.0, "self_bleu_2": 0.0}
