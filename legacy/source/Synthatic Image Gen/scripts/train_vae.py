import csv
import json
import sys
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    EPOCHS,
    LATENT_DIM,
    LEARNING_RATE,
    METRICS_PATH,
    NUM_WORKERS,
    SPLITS_DIR,
    VAE_CHECKPOINT_PATH,
)
from models import VAE
from scripts.common import load_cifar10, make_subset, seed_everything


def vae_loss(reconstruction, x, mu, logvar):
    reconstruction_loss = nn.functional.mse_loss(reconstruction, x, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction_loss + kl_loss, reconstruction_loss, kl_loss


def main():
    seed_everything()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    split_path = SPLITS_DIR / "cifar10_v1_splits.json"
    if not split_path.exists():
        raise FileNotFoundError("Run python scripts/prepare_data.py before training.")

    splits = json.loads(split_path.read_text(encoding="utf-8"))
    dataset = make_subset(load_cifar10(train=True), splits["train"])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VAE(latent_dim=LATENT_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    rows = [["epoch", "loss", "reconstruction_loss", "kl_loss"]]
    for epoch in range(1, EPOCHS + 1):
        model.train()
        totals = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0}

        for x, _ in loader:
            x = x.to(device)
            optimizer.zero_grad()
            reconstruction, mu, logvar = model(x)
            loss, reconstruction_loss, kl_loss = vae_loss(reconstruction, x, mu, logvar)
            loss.backward()
            optimizer.step()

            totals["loss"] += loss.item()
            totals["reconstruction"] += reconstruction_loss.item()
            totals["kl"] += kl_loss.item()

        item_count = len(loader.dataset)
        rows.append([
            epoch,
            totals["loss"] / item_count,
            totals["reconstruction"] / item_count,
            totals["kl"] / item_count,
        ])
        print(f"Epoch {epoch}/{EPOCHS} loss={rows[-1][1]:.4f} recon={rows[-1][2]:.4f} kl={rows[-1][3]:.4f}")

    torch.save({"model_state": model.state_dict(), "latent_dim": LATENT_DIM}, VAE_CHECKPOINT_PATH)
    with METRICS_PATH.open("w", newline="", encoding="utf-8") as metrics_file:
        csv.writer(metrics_file).writerows(rows)
    print(f"Saved checkpoint to {VAE_CHECKPOINT_PATH}")
    print(f"Saved training metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
