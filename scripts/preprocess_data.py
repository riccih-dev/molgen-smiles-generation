"""
Convert the raw MOSES CSVs into plain SMILES-per-line files used by the rest
of the pipeline (train.py, generate.py, evaluate.py).

Usage
-----
    python scripts/preprocess_data.py
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data/raw"
OUT_DIR = ROOT / "data"


def preprocess() -> None:
    train_df = pd.read_csv(RAW_DIR / "train.csv")
    test_df = pd.read_csv(RAW_DIR / "test.csv")

    train_smiles = train_df["SMILES"].dropna().tolist()
    test_smiles = test_df["SMILES"].dropna().tolist()

    (OUT_DIR / "smiles_train.txt").write_text("\n".join(train_smiles) + "\n")
    (OUT_DIR / "smiles_test.txt").write_text("\n".join(test_smiles) + "\n")

    print(f"Train: {len(train_smiles):,} SMILES -> data/smiles_train.txt")
    print(f"Test:  {len(test_smiles):,} SMILES -> data/smiles_test.txt")


if __name__ == "__main__":
    preprocess()
