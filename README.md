# MolGen — SMILES Molecule Generation with an LSTM Language Model

Generate realistic drug-like molecules by training a character-level LSTM on
SMILES strings, then evaluate the generated set with the standard
generative-chemistry metrics: validity, uniqueness, novelty, and FCD
(Fréchet ChemNet Distance).

This is a from-scratch rebuild of a coursework project on a fully public
dataset — no university-owned data, splits, or reference statistics are
used anywhere in this repo.

---

## Dataset

[MOSES](https://github.com/molecularsets/moses) (Molecular Sets, Polykovskiy
et al. 2020) — the standard public benchmark for molecular generative models.
MIT-licensed, ~1.9M drug-like molecules filtered from ZINC with fixed
train/test splits. It's a natural fit here because it's explicitly designed
around the same metrics this project evaluates (validity, uniqueness,
novelty, FCD).

---

## Project structure

```
MolGen/
├── data/
│   ├── raw/                    ← downloaded MOSES CSVs
│   ├── smiles_train.txt        ← training SMILES (one per line)
│   ├── smiles_test.txt         ← held-out test SMILES
│   └── test_stats.p            ← FCD reference stats (mean/cov), computed from smiles_test.txt
├── utils/
│   ├── tokenizer.py            ← character-level SMILES tokenizer
│   ├── dataset.py              ← PyTorch Dataset with disk caching
│   └── metrics.py              ← canonicalization + FCD helpers
├── models/
│   └── baseline_rnn.py         ← 2-layer LSTM language model
├── scripts/
│   ├── download_data.py        ← download MOSES train/test CSVs
│   ├── preprocess_data.py      ← CSV -> plain SMILES-per-line files
│   └── compute_test_stats.py   ← build data/test_stats.p from the test split
├── checkpoints/                ← model weights + tokenizer (created by train.py)
├── results/                    ← generated molecule sets (created by generate.py)
├── train.py                    ← training script
├── generate.py                 ← generation + filtering script
├── evaluate.py                 ← validity / uniqueness / novelty / FCD
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Download & prepare data
python scripts/download_data.py
python scripts/preprocess_data.py
python scripts/compute_test_stats.py   # FCD reference stats from the test split

# 2. Train
python train.py

# 3. Generate molecules
python generate.py

# 4. Evaluate
python evaluate.py --submission results/generated_temp1.0.txt
```

---

## Model

2-layer character-level LSTM language model (~3.5M parameters): embedding
(128) → LSTM (hidden size 512) → linear projection over the vocabulary.
Trained with teacher forcing (predict next character given all previous
ones) on a random subsample of the training set. See `train.py` for all
hyperparameters.

Molecules are generated autoregressively, sampling from the model's output
distribution one character at a time until an end-of-sequence token. Sampling
supports both **temperature** scaling and **nucleus (top-p)** filtering —
see `generate.py`.

---

## Metrics

- **Validity** — fraction of generated strings that RDKit can parse
- **Uniqueness** — fraction that are distinct after canonicalization
- **Novelty** — fraction not present in the training set
- **FCD** — Fréchet distance between ChemNet activations of generated vs.
  held-out test molecules; the standard measure of how well the generated
  distribution matches real drug-like chemical space

`generate.py` filters as it samples so validity = uniqueness = novelty = 1.0
by construction, leaving FCD as the metric that actually reflects model
quality.

---

## Dependencies

```
torch
rdkit
pandas
numpy
fcd
```
