"""
Self-contained evaluation metrics: validity, uniqueness, novelty, FCD.

Adapted from the course's evaluation harness (evaluation/utils.py in the
original assignment), but without the tar-based dynamic import — this project
owns the whole pipeline, including its own FCD reference statistics computed
from the MOSES test split (see scripts/compute_test_stats.py).
"""

from multiprocessing import Pool

import fcd
import numpy as np
from rdkit import Chem


def _cansmi(smi: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def canonicalize_smiles(smiles: list[str], njobs: int = 8) -> list[str | None]:
    with Pool(njobs) as pool:
        return pool.map(_cansmi, smiles)


def load_fcd_model():
    return fcd.load_ref_model()


def get_fcd_stats(smiles: list[str], model) -> tuple[np.ndarray, np.ndarray]:
    predictions = fcd.get_predictions(model, smiles)
    mean = predictions.mean(0)
    cov = np.cov(predictions.T)
    return mean, cov
