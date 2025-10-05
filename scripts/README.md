# Scripts

- `run_metrics.py`: Command-line helper that reads human and generated text files (one sample per line) and reports Self-BLEU scores together with an approximate MAUVE divergence. Use it to benchmark checkpoints without opening a notebook.

**Usage example**

```powershell
python -m scripts.run_metrics --human data/human_samples.txt --generated data/generated_samples.txt --max-samples 200
```

The first run will download the specified Hugging Face encoder model (default: `bert-base-uncased`). Reuse cached models between runs for faster evaluations.
