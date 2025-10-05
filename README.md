# Text GAN Toolkit

A modular research repository for building, training, and evaluating GAN-based text generators. It packages the original experimental scripts into a reusable `src/text_gan_toolkit` library, adds curated documentation, and ships notebooks plus CLI helpers to accelerate future experiments.

## Highlights

- **Modular package** with adaptive schedulers, enhanced feedback loops, WGAN-GP losses, relational memory models, and training utilities.
- **Research-ready notebooks** that span baseline GAN training through enhanced feedback and WGAN variants.
- **Evaluation helpers** including Self-BLEU and an approximate MAUVE scorer, with a CLI for batch comparison runs.
- **Documentation bundle** covering model choices, metric trade-offs, roadmap items, and research summaries.

## Repository layout

```
.
├── assets/                     # Placeholder for figures or generated samples
├── data/                       # Place raw datasets or preprocessed corpora here
├── docs/                       # Markdown references and roadmap material
├── notebooks/                  # Reorganized experiment notebooks
├── scripts/                    # Command-line utilities (e.g., evaluation helpers)
├── src/
│   └── text_gan_toolkit/       # Installable Python package with GAN utilities
├── tests/                      # Lightweight unit tests (skipped if deps missing)
├── LICENSE                     # MIT license
├── README.md                   # You are here
└── requirements.txt            # Runtime dependencies
```

## Getting started

1. **Create a virtual environment** (PowerShell syntax):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Make the package importable** (editable install for local development):
   ```powershell
   pip install -e .
   ```

## Quick usage

```python
from text_gan_toolkit import (
    AdaptiveGANScheduler,
    EnhancedFeedbackMechanism,
    RelGANGenerator,
    WGANLoss,
)

# Set up optimizers and schedulers
scheduler = AdaptiveGANScheduler(gen_optimizer, disc_optimizer)

# Enhanced feedback loop
feedback = EnhancedFeedbackMechanism(temperature=0.7)
human_score, soft_embeddings = feedback.get_feedback(
    logits=batch_logits,
    embedding_matrix=embedding_layer.weight,
    discriminator_forward=discriminator,
)

# Relational-memory enhanced generator wrapper
relgan = RelGANGenerator(base_generator)
outputs = relgan(input_ids, attention_mask)
```

See the notebooks for full training loops and evaluation workflows.

## Notebooks

Open the curated notebooks under `notebooks/` for end-to-end experiments:
- `gan_text_generation.ipynb` – baseline regression-based GAN pipeline.
- `enhanced_gan_text_generation.ipynb` – quality/diversity feedback experiments.
- `novel_text_gan_methodology.ipynb` – comprehensive research walkthrough.
- `wgan_v1.ipynb` / `wgan_v2.ipynb` – WGAN-GP stability studies.

## Command-line evaluation

Run the bundled script to score generated samples against human references:

```powershell
python -m scripts.run_metrics --human data/human.txt --generated data/generated.txt --max-samples 200
```

The first execution downloads the specified Hugging Face encoder (default `bert-base-uncased`). Subsequent runs reuse cached weights.

## Tests

Install development extras and execute the test suite (tests auto-skip if PyTorch or NLTK are missing):

```powershell
pip install -r requirements-dev.txt
pytest
```

## Documentation

Additional notes live in `docs/`:
- Model selection guides
- Evaluation metric primers
- Project roadmap & progress checklist
- Research summary on regression-style text GANs

## Roadmap

Future enhancements include richer visualization tooling, semi-supervised training schedules, and expanded automated metrics (Distinct-N, BERTScore dashboards, etc.). See `docs/roadmap.md` for the prioritized list.

## License

Released under the MIT License. See `LICENSE` for details.
