"""
Compute FCD reference statistics (mean, covariance of ChemNet activations)
from the MOSES test split. This replaces the professor-provided
`test_stats.p` from the original assignment with one derived entirely from
public data, so FCD can be evaluated without any university-owned files.

Usage
-----
    python scripts/compute_test_stats.py
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from utils.metrics import get_fcd_stats, load_fcd_model

DATA_DIR = ROOT / "data"


def main() -> None:
    with open(DATA_DIR / "smiles_test.txt") as f:
        smiles_test = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(smiles_test):,} test SMILES")

    model = load_fcd_model()
    mean, cov = get_fcd_stats(smiles_test, model)

    out_path = DATA_DIR / "test_stats.p"
    with open(out_path, "wb") as f:
        pickle.dump((mean, cov), f)
    print(f"Saved FCD reference stats -> {out_path}")


if __name__ == "__main__":
    main()
