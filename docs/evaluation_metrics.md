# Evaluation Metrics for Text GANs

Use a mix of automated, semantic, and human-in-the-loop metrics to capture both quality and diversity of generated text.

## Discriminator-Centric Measures
- **Average discriminator score**: Higher scores imply the discriminator perceives text as more human-like.
- **Detector model score**: Run third-party detectors to estimate the probability text is AI-generated.

## Diversity Indicators
- **Self-BLEU**: Lower scores indicate greater sample diversity.
- **Distinct-N**: Ratio of unique n-grams to total n-grams; higher values reward variety.
- **Repetition rate & n-gram entropy**: Quantify mechanical repetition and randomness.

## Reference-Based Metrics
- **BLEU / ROUGE**: Measure n-gram overlap (precision and recall) against reference corpora.
- **METEOR**: Incorporates stemming and synonym matching for flexible comparisons.
- **BERTScore**: Embedding-based similarity that aligns better with semantics.

## Language-Model Probes
- **Perplexity**: Lower values indicate better fit to natural language distributions.
- **Semantic coherence**: Use sentence embeddings to ensure consecutive sentences flow logically.

## Distributional Metrics
- **MAUVE**: Divergence frontier comparing human and generated distributions in embedding space.
- **Embedding distance**: Cosine similarity across sample sets using contextual encoders.

## Human & LLM Feedback
- **Human judgment studies**: Rate fluency, coherence, style, and creativity.
- **Turing-style tests**: Measure how often humans mistake generated text for real writing.
- **LLM-as-a-judge (e.g., G-Eval)**: Structured prompts for large models to deliver rubric-based scores.

## Linguistic Complexity
- **Grammaticality checks**: Tools like spaCy or LanguageTool catch structural issues.
- **Syntactic complexity**: Average sentence length, parse tree depth, and error counts.

Mixing these metrics yields a more reliable view of both realism and diversity, guiding iterative improvements to GAN architectures and training loops.
