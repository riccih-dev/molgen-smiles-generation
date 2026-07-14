"""
Evaluate a generated-molecules file: validity, uniqueness, novelty, FCD.

Usage
-----
    python evaluate.py --submission results/generated_temp1.0.txt
"""

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from utils.metrics import canonicalize_smiles, get_fcd_stats, load_fcd_model
import fcd

DATA_DIR = ROOT / "data"


def evaluate(submission_path: str) -> dict:
    with open(DATA_DIR / "smiles_train.txt") as f:
        smiles_train = {s for s in f.read().split() if s}

    with open(submission_path) as f:
        smiles_gen = [s for s in f.read().split() if s][:10_000]

    smiles_can = canonicalize_smiles(smiles_gen)
    smiles_valid = [s for s in smiles_can if s is not None]
    smiles_unique = set(smiles_valid)
    smiles_novel = smiles_unique - smiles_train

    validity = len(smiles_valid) / len(smiles_gen)
    uniqueness = len(smiles_unique) / len(smiles_gen)
    novelty = len(smiles_novel) / len(smiles_gen)

    with open(DATA_DIR / "test_stats.p", "rb") as f:
        mean_test, cov_test = pickle.load(f)

    model = load_fcd_model()
    mean_gen, cov_gen = get_fcd_stats(smiles_valid, model)
    fcd_value = fcd.calculate_frechet_distance(
        mu1=mean_gen, mu2=mean_test, sigma1=cov_gen, sigma2=cov_test
    )

    return {
        "validity": validity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "fcd": fcd_value,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=str, required=True)
    args = parser.parse_args()

    metrics = evaluate(args.submission)
    print("\n--- Evaluation ---")
    for name, value in metrics.items():
        print(f"  {name:<10} {value:.4f}")
