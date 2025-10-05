# Lightweight Language Models for Text GAN Experiments

The following models are practical alternatives to DistilGPT-2 when you need compact yet expressive generators that run comfortably on Kaggle, Colab, or similar GPU-constrained environments.

## Recommended Baselines

### GPT-Neo 125M
- **Why it works:** Trained on The Pile with 125M parameters, offering slightly better diversity than DistilGPT-2.
- **Resources:** ~500–600 MB in FP16; fine-tunes reliably with mixed precision and modest batch sizes.
- **Trade-offs:** Comparable footprint to DistilGPT-2 with noticeable quality gains.

### OPT 125M
- **Why it works:** GPT-style model from Meta with optimizations for efficient inference.
- **Resources:** ~500–600 MB in FP16; ideal for single GPU notebooks.
- **Trade-offs:** Similar quality to GPT-Neo; pick the one that better matches your preferred tooling.

## Stretch Models

### TinyLLaMA (pruned or distilled)
- **Why it works:** Superior coherence when you can source a community-pruned checkpoint (~300–500M parameters).
- **Resources:** Around 1–1.5 GB in FP16. Requires careful FP16 training and smaller batch sizes.
- **Trade-offs:** Extra setup effort but excellent fluency once configured.

## Ultra-Light Options

### DistilBERT with a causal LM head
- **Why it works:** Just 66M parameters, lightning fast to fine-tune and deploy.
- **Resources:** ~250–300 MB in FP16; leaves room for a heavier discriminator.
- **Trade-offs:** Needs architectural tweaks to act as a generator and may sound less natural than GPT-like models.

### MiniLM with a causal LM head
- **Why it works:** 22M–33M parameters, perfect for rapid prototyping.
- **Resources:** ~100–150 MB in FP16.
- **Trade-offs:** Lowest resource cost but expect simpler, more templated generations.

## Quick Comparison

| Model | Params | FP16 Memory | Strengths | Considerations |
| ----- | ------ | ----------- | --------- | -------------- |
| DistilGPT-2 | 117M | ~500 MB | Strong baseline | Reference point |
| GPT-Neo 125M | 125M | ~500–600 MB | Great diversity | Slightly larger than DistilGPT-2 |
| OPT 125M | 125M | ~500–600 MB | Well-documented | Similar to GPT-Neo |
| TinyLLaMA (distilled) | 300–500M | ~1–1.5 GB | Superb fluency | Heavier; needs FP16 |
| DistilBERT + LM head | 66M | ~250–300 MB | Very fast iterations | Requires architecture tweak |
| MiniLM + LM head | 22–33M | ~100–150 MB | Minimal footprint | Simplified generations |

## Practical Tips

- Enable `torch.cuda.amp` for mixed-precision training.
- Combine gradient checkpointing with smaller batches to tame memory spikes.
- Save frequent checkpoints to dodge runtime limits.

Use this list to pick the generator backbone that best matches your resource budget and text quality goals.
