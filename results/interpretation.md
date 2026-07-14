# MolGen — Results & Interpretation

## Setup

- Model: 2-layer LSTM language model, ~3.43M parameters (embedding 128, hidden 512)
- Training data: 100,000 SMILES randomly sampled (seed=42) from the MOSES train split (1,584,663 total)
- Training: 5 epochs, batch size 256, Adam, step-decay LR (1e-3 → 5e-4 → 2.5e-4)
- Generation: sampled at temperature 1.0 until 10,000 valid/unique/novel molecules were collected
- FCD reference: mean/covariance of ChemNet activations over the full MOSES test split (176,074 molecules)

## Training loss

| Epoch | Loss |
|---|---|
| 1 | 0.998 |
| 2 | 0.689 |
| 3 | 0.642 |
| 4 | 0.624 |
| 5 | 0.608 |

Converges quickly and smoothly — most of the learning happens in epoch 1–2, with diminishing returns afterward (same pattern as the original coursework baseline on the university dataset).

## Results

| Metric | Value |
|---|---|
| Validity | 1.000 |
| Uniqueness | 1.000 |
| Novelty | 1.000 |
| **FCD** | **0.374** |

Validity/uniqueness/novelty are 1.000 by construction — `generate.py` filters out invalid, duplicate, and training-set molecules while sampling (raw per-batch validity before filtering was ~80%). FCD is therefore the only metric that reflects how well the model actually learned the chemical distribution.

## Interpretation

**FCD of 0.374 is a strong result for a 5-epoch baseline.** For context, the original [MOSES benchmark paper](https://github.com/molecularsets/moses) (Polykovskiy et al. 2020) reports approximate FCD/Test values for standard baselines trained on the *full* dataset: CharRNN ≈ 0.07, VAE ≈ 0.10, LatentGAN ≈ 0.30, JTN-VAE ≈ 0.40, AAE ≈ 0.56, and non-neural baselines (N-gram, HMM) in the single-to-double digits. Our result (0.374) lands in the same range as JTN-VAE/LatentGAN despite using only ~6% of the training data and a fraction of the training budget of published baselines — mainly because MOSES is a curated, filtered dataset (drug-likeness + medicinal-chemistry filters applied upstream), so even a simple character-level model converges onto a plausible region of chemical space fairly quickly.

This also explains why FCD here (0.374) is much lower than in the original assignment on the university's dataset (best result there: 1.307, after 6 epochs) — that dataset was less curated/filtered, spanning a wider and harder-to-model chemical space.

## Next steps (not run here)

- **More data / epochs**: train on the full 1.58M molecules, or resume for more epochs — MOSES baselines that beat CharRNN's 0.07 typically use the full dataset and more compute.
- **Temperature/sampling sweep**: temperature 1.0 was used as a reasonable default; a systematic sweep (0.8–1.3, plus nucleus sampling) could shift the validity/diversity trade-off further, as explored in the original coursework project.
- **Architecture**: a Transformer decoder typically outperforms LSTMs on this task at comparable scale.
