import os
import torch
from torch.utils.data import Dataset

from utils.tokenizer import Tokenizer


class SMILESDataset(Dataset):
    """
    feed training data to the model efficiently

    Encode sequences with tokenizer and pad them all to the same length and cache to disk.
    If encoded seq already in cache, skip tokenization.
    """

    def __init__(
        self, smiles_list: list[str], tokenizer: Tokenizer, max_len: int | None = None
    ):
        self.tokenizer = tokenizer
        cache_path = f"data/encoded_cache_{len(smiles_list)}.pt"

        if os.path.exists(cache_path):
            # if seq already stored in cache, just load it
            print(f"Loading encoded sequences from cache ({cache_path})...")
            self.encoded = torch.load(cache_path, weights_only=False)
        else:
            # encode SMILES with tokenizer
            # store result as cache to avoid to re-encode every time
            print(f"Encoding {len(smiles_list):,} SMILES (first time only)...")
            self.encoded = [tokenizer.encode(s) for s in smiles_list]
            torch.save(self.encoded, cache_path)
            print(f"Saved cache to {cache_path}")

        if max_len is None:
            max_len = max(len(e) for e in self.encoded)
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> torch.Tensor:
        seq = self.encoded[idx][: self.max_len]
        # trims to max length and pads shorter sequences with zeros so every row in a batch is the same size
        padded = seq + [self.tokenizer.pad_idx] * (self.max_len - len(seq))
        return torch.tensor(padded, dtype=torch.long)
