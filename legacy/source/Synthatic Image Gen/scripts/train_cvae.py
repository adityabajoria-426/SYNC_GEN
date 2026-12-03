import csv
import sys
import time
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    CHECKPOINT_DIR,
    CVAE_BATCH_SIZE,
    CVAE_CHECKPOINT_PATH,
    CVAE_EMBED_DIM,
    CVAE_EPOCHS,
    CVAE_LATENT_DIM,
    CVAE_LEARNING_RATE,
    CVAE_METRICS_PATH,
    CVAE_NUM_CLASSES,
    CVAE_SUBSET_SIZE,
    NUM_WORKERS,
    RESULTS_DIR,
)
from models import CVAE
from scripts.common import load_cifar10, seed_everything


def cvae_loss(reconstruction, x, mu, logvar):
    reconstruction_loss = nn.functional.mse_loss(reconstruction, x, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction_loss + kl_loss, reconstruction_loss, kl_loss


def main():
    seed_everything()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_cifar10(train=True)
    if CVAE_SUBSET_SIZE < len(dataset):
        indices = torch.randperm(len(dataset))[:CVAE_SUBSET_SIZE].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)

    workers = NUM_WORKERS if NUM_WORKERS else 2
    loader = DataLoader(
        dataset,
        batch_size=CVAE_BATCH_SIZE,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Training set: {len(dataset)} images, batch size {CVAE_BATCH_SIZE}, {CVAE_EPOCHS} epochs")

    model = CVAE(
        latent_dim=CVAE_LATENT_DIM,
        num_classes=CVAE_NUM_CLASSES,
        embed_dim=CVAE_EMBED_DIM,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=CVAE_LEARNING_RATE)

    rows = [["epoch", "loss", "reconstruction_loss", "kl_loss", "seconds"]]
    started_at = time.time()

    for epoch in range(1, CVAE_EPOCHS + 1):
        model.train()
        epoch_start = time.time()
        totals = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0}

        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            reconstruction, mu, logvar = model(x, y)
            loss, reconstruction_loss, kl_loss = cvae_loss(reconstruction, x, mu, logvar)
            loss.backward()
            optimizer.step()

            totals["loss"] += loss.item()
            totals["reconstruction"] += reconstruction_loss.item()
            totals["kl"] += kl_loss.item()

        item_count = len(loader.dataset)
        elapsed = time.time() - epoch_start
        rows.append([
            epoch,
            totals["loss"] / item_count,
            totals["reconstruction"] / item_count,
            totals["kl"] / item_count,
            round(elapsed, 1),
        ])
        print(
            f"Epoch {epoch}/{CVAE_EPOCHS} "
            f"loss={rows[-1][1]:.4f} recon={rows[-1][2]:.4f} kl={rows[-1][3]:.4f} "
            f"({elapsed:.1f}s)"
        )

        if epoch % 10 == 0 or epoch == CVAE_EPOCHS:
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "latent_dim": CVAE_LATENT_DIM,
                    "num_classes": CVAE_NUM_CLASSES,
                    "embed_dim": CVAE_EMBED_DIM,
                    "epoch": epoch,
                },
                CVAE_CHECKPOINT_PATH,
            )

    total_time = time.time() - started_at
    print(f"Total training time: {total_time / 60:.1f} min")

    with CVAE_METRICS_PATH.open("w", newline="", encoding="utf-8") as metrics_file:
        csv.writer(metrics_file).writerows(rows)
    print(f"Saved checkpoint to {CVAE_CHECKPOINT_PATH}")
    print(f"Saved training metrics to {CVAE_METRICS_PATH}")


if __name__ == "__main__":
    main()
