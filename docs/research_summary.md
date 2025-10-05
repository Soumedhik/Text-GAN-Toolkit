# Research Notes: Regression-Based Text GANs

## Motivation
- Adapting GANs to discrete text remains challenging due to non-differentiable sampling.
- Reinforcement learning, Gumbel-Softmax, and relaxed objectives are popular workarounds.
- Regression-style discriminators offer richer guidance than binary classifiers.

## Generator Insights
- Lightweight GPT derivatives (e.g., GPT-Neo 125M) balance fluency and resource usage.
- RelGAN-style relational memory improves long-range coherence by augmenting embeddings.
- Feedback loops that re-inject discriminator signals help reduce mode collapse.

## Discriminator Design
- BiLSTM-based regressors capture bidirectional context when scoring “human-ness.”
- Regression outputs provide continuous feedback that can stabilize training.
- Works such as MCGAN and QRGAN reinterpret adversarial loss as regression/quantile tasks.

## Feedback Strategies
- Straight-through Gumbel-Softmax maintains differentiability for token sampling.
- Multiple embedding samples per sequence improve the discriminator’s signal-to-noise ratio.
- Quality/diversity trade-offs can be tuned via weighting factors in the generator loss.

## Evaluation Landscape
- Combine surface-form metrics (BLEU, ROUGE, Self-BLEU) with embedding metrics (BERTScore, MAUVE).
- Human or LLM-driven evaluations continue to be the gold standard for “human-ness.”

## Future Directions
- Explore semi-supervised fine-tuning with mixed real/generated batches.
- Add visualization dashboards (t-SNE/UMAP) to inspect latent coverage.
- Investigate LLM-as-a-judge pipelines for scalable qualitative assessment.
