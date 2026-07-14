"""Train the LSTM language model on SMILES data."""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.tokenizer import Tokenizer
from utils.dataset import SMILESDataset
from models.baseline_rnn import BaselineRNN

DATA_PATH = "data/smiles_train.txt"
CHECKPOINT_DIR = "checkpoints"

EPOCHS = 5  # total epochs to run (resumes from RESUME_FROM if set)
RESUME_FROM = None  # e.g. "checkpoints/checkpoint_epoch05.pt" to continue training

BATCH_SIZE = 256
SUBSAMPLE = 100_000  # None = use full dataset; int = random subsample
LR = 1e-3
MAX_LEN = 122  # cap at 120 tokens + SOS + EOS
EMBED_DIM = 128
HIDDEN_SIZE = 512
NUM_LAYERS = 2
DROPOUT = 0.1
GRAD_CLIP = 1.0
LR_STEP = 2  # learning rate: how big each adjustment step is => halves every 2 epochs, starts fast, then fine-tunes
LR_GAMMA = 0.5


def train() -> None:
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    #  Load data ──────────────────────────────────────────────────────────────
    import random

    with open(DATA_PATH) as f:
        smiles = [line.strip() for line in f if line.strip()]
    if SUBSAMPLE is not None and SUBSAMPLE < len(smiles):
        random.seed(42)
        smiles = random.sample(smiles, SUBSAMPLE)
    print(f"Using {len(smiles):,} SMILES")

    # Tokenizer ──────────────────────────────────────────────────────────────
    tokenizer = Tokenizer()
    tokenizer.build_vocab(smiles)
    print(f"Vocab size: {tokenizer.vocab_size}")
    tokenizer.save(os.path.join(CHECKPOINT_DIR, "tokenizer.pkl"))

    # Dataset / DataLoader ───────────────────────────────────────────────────
    dataset = SMILESDataset(smiles, tokenizer, max_len=MAX_LEN)
    num_workers = 0 if device.type in ("mps", "cpu") else min(4, os.cpu_count() or 1)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    print(f"Batches per epoch: {len(loader)}")

    # Model ──────────────────────────────────────────────────────────────────
    model = BaselineRNN(
        vocab_size=tokenizer.vocab_size,
        embed_dim=EMBED_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        pad_idx=tokenizer.pad_idx,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=LR_STEP, gamma=LR_GAMMA
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_idx)

    # Resume from checkpoint ─────────────────────────────────────────────────
    start_epoch = 1
    if RESUME_FROM and os.path.exists(RESUME_FROM):
        ckpt = torch.load(RESUME_FROM, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        for _ in range(ckpt["epoch"]):
            scheduler.step()
        print(f"Resumed from epoch {ckpt['epoch']} (loss {ckpt['loss']:.4f})")

    # Training loop ──────────────────────────────────────────────────────────
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(loader, 1):
            batch = batch.to(device)  # (B, T)
            x, y = batch[:, :-1], batch[:, 1:]

            logits, _ = model(x)  # (B, T-1, V)
            B, T, V = logits.shape
            loss = criterion(logits.reshape(B * T, V), y.reshape(B * T))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            total_loss += loss.item()
            if step % 100 == 0:
                print(
                    f"  Epoch {epoch} | step {step}/{len(loader)} | loss {total_loss/step:.4f}"
                )

        avg_loss = total_loss / len(loader)
        print(
            f"Epoch {epoch}/{EPOCHS} | loss {avg_loss:.4f} | lr {scheduler.get_last_lr()[0]:.6f}"
        )
        scheduler.step()

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
                "vocab_size": tokenizer.vocab_size,
                "embed_dim": EMBED_DIM,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "pad_idx": tokenizer.pad_idx,
            },
            os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch{epoch:02d}.pt"),
        )

    print("Training complete.")


if __name__ == "__main__":
    train()
