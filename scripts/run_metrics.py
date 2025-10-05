"""CLI helper to evaluate generated text with Self-BLEU and a MAUVE approximation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from text_gan_toolkit.metrics import MAUVEScorer, calculate_self_bleu  # type: ignore[import]


def _read_lines(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def _ensure_samples(name: str, samples: Iterable[str]) -> List[str]:
    values = list(samples)
    if not values:
        raise ValueError(f"No samples loaded from {name}. Provide at least one non-empty line.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated text against human references.")
    parser.add_argument("--human", type=Path, required=True, help="Text file with one human-written sample per line.")
    parser.add_argument(
        "--generated", type=Path, required=True, help="Text file with one generated sample per line."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="bert-base-uncased",
        help="Hugging Face model used for contextual embeddings (default: bert-base-uncased).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optionally limit the number of samples evaluated for each set.",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Show progress bars when computing Self-BLEU (useful for large sample sets).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    human_texts = _ensure_samples("--human", _read_lines(args.human))
    generated_texts = _ensure_samples("--generated", _read_lines(args.generated))

    print("\nLoading contextual encoder… (this can take a minute on first launch)")
    mauve = MAUVEScorer(model_name=args.model_name)
    mauve_score = mauve.score(human_texts, generated_texts, max_samples=args.max_samples)

    self_bleu = calculate_self_bleu(
        generated_texts,
        sample_size=args.max_samples,
        progress=args.progress,
    )

    print("\nEvaluation Summary")
    print("-------------------")
    print(f"MAUVE (approximate): {mauve_score:.4f}")
    for key, value in self_bleu.items():
        print(f"{key.upper()}: {value:.4f}")


if __name__ == "__main__":
    main()
