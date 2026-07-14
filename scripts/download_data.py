"""
Download the MOSES benchmark dataset (public, MIT-licensed).

MOSES (Molecular Sets, Polykovskiy et al. 2020) is the standard public
benchmark for SMILES generative models: it ships fixed train/test splits and
is designed around exactly the metrics used here (validity, uniqueness,
novelty, FCD). Source: https://github.com/molecularsets/moses

Usage
-----
    python scripts/download_data.py
"""

import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data/raw"

# git-lfs media endpoint resolves to the actual CSV content (raw.githubusercontent.com
# only returns the LFS pointer file for these paths)
BASE_URL = "https://media.githubusercontent.com/media/molecularsets/moses/master/data"
FILES = ["train.csv", "test.csv"]


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname in FILES:
        dest = RAW_DIR / fname
        if dest.exists():
            print(f"Already downloaded: {dest}")
            continue
        url = f"{BASE_URL}/{fname}"
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"  saved ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    download()
