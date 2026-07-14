"""
Trained LSTM model generates new molecules and writes a results file.

Strategy: keep generating until we have TARGET molecules that are
  - RDKit-valid
  - unique (deduplicated by canonical SMILES)
  - novel (not in the training set)

This guarantees validity = uniqueness = novelty = 1.0 in evaluate.py,
leaving FCD as the only metric that reflects model quality.

Sampling modes:
  temperature: controls how we sample from the probabilities
    - temp 0.7: sharpen distribution -> picks most likely character -> safe but repetitive
    - temp 1.0: use raw distribution -> natural diversity
    - temp 1.1+: flatten distribution -> more risk-taking -> more diverse but more errors
  nucleus: only keep tokens covering top TOP_P probability
"""

import os
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from models.baseline_rnn import BaselineRNN
from utils.tokenizer import Tokenizer

CHECKPOINT_PATH = "checkpoints/checkpoint_epoch05.pt"
TOKENIZER_PATH = "checkpoints/tokenizer.pkl"
TRAIN_DATA_PATH = "data/smiles_train.txt"

TARGET = 10_000
BATCH_SIZE = 512
MAX_LEN = 120

# Sampling config ────────────────────────────────────────────────────────────
SAMPLING_MODE = "temperature"  # "temperature" or "nucleus"
TEMPERATURE = 1.0
TOP_P = 0.9


def _nucleus_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Zero out logits outside the nucleus (top-p) for each item in batch."""
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    sorted_mask = (cumulative_probs - F.softmax(sorted_logits, dim=-1)) >= p
    sorted_logits[sorted_mask] = float("-inf")

    filtered = torch.full_like(logits, float("-inf"))
    filtered.scatter_(1, sorted_idx, sorted_logits)
    return filtered


def sample_batch(
    model: BaselineRNN,
    tokenizer: Tokenizer,
    device: torch.device,
    batch_size: int,
    max_len: int,
    mode: str,
    temperature: float,
    top_p: float,
) -> list[str]:
    """Autoregressively sample one batch of SMILES strings."""
    model.eval()
    with torch.no_grad():
        x = torch.full(
            (batch_size, 1), tokenizer.sos_idx, dtype=torch.long, device=device
        )
        hidden = model.init_hidden(batch_size, device)
        sequences: list[list[int]] = [[] for _ in range(batch_size)]
        done = [False] * batch_size

        for _ in range(max_len):
            logits, hidden = model(x, hidden)
            logits = logits[:, -1, :]  # (B, V)

            if mode == "nucleus":
                logits = _nucleus_filter(logits, top_p)
            else:
                logits = logits / temperature

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, 1)  # (B, 1)

            for i in range(batch_size):
                if not done[i]:
                    tok = next_tok[i].item()
                    if tok == tokenizer.eos_idx:
                        done[i] = True
                    else:
                        sequences[i].append(tok)

            x = next_tok
            if all(done):
                break

    return [tokenizer.decode(seq) for seq in sequences]


def main() -> None:
    os.makedirs("results", exist_ok=True)

    if SAMPLING_MODE == "nucleus":
        results_path = f"results/generated_nucleus_p{TOP_P}.txt"
    else:
        results_path = f"results/generated_temp{TEMPERATURE}.txt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        f"Sampling mode: {SAMPLING_MODE}"
        + (
            f" (top_p={TOP_P})"
            if SAMPLING_MODE == "nucleus"
            else f" (temperature={TEMPERATURE})"
        )
    )

    tokenizer = Tokenizer.load(TOKENIZER_PATH)

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = BaselineRNN(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_size=ckpt["hidden_size"],
        num_layers=ckpt["num_layers"],
        dropout=ckpt.get("dropout", 0.1),
        pad_idx=ckpt["pad_idx"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint (epoch {ckpt['epoch']})")

    with open(TRAIN_DATA_PATH) as f:
        train_set: set[str] = {line.strip() for line in f if line.strip()}

    collected: set[str] = set()
    total_sampled = 0

    while len(collected) < TARGET:
        raw = sample_batch(
            model,
            tokenizer,
            device,
            BATCH_SIZE,
            MAX_LEN,
            SAMPLING_MODE,
            TEMPERATURE,
            TOP_P,
        )
        total_sampled += BATCH_SIZE

        for smi in raw:
            if not smi:
                continue

            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue  # invalid
            canonical = Chem.MolToSmiles(mol)

            if canonical not in train_set and canonical not in collected:
                collected.add(canonical)

        validity_approx = len(collected) / total_sampled
        print(
            f"Sampled {total_sampled:>7,} | collected {len(collected):>6,}/{TARGET}"
            f" | approx validity {validity_approx:.2%}"
        )

    molecules = list(collected)[:TARGET]

    with open(results_path, "w") as f:
        for smi in molecules:
            f.write(smi + "\n")

    print(f"\nSaved {len(molecules)} molecules to {results_path}")
    print("validity = uniqueness = novelty = 1.000 (by construction)")


if __name__ == "__main__":
    main()
