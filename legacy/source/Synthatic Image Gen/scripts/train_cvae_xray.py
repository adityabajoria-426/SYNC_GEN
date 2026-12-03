"""Train the chest X-ray CVAE.

Reads prepared tensors from `XRAY_SPLITS_DIR`, trains a `CVAEXRay` on the
train split, logs per-epoch metrics to `XRAY_CVAE_METRICS_PATH`, and saves
the model to `XRAY_CVAE_CHECKPOINT_PATH`. At the end it writes two figures:
reconstructions on validation images, and class-conditioned samples.
"""

import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    CHECKPOINT_DIR,
    FIGURES_DIR,
    NUM_WORKERS,
    RESULTS_DIR,
    XRAY_CLASS_NAMES,
    XRAY_CVAE_BATCH_SIZE,
    XRAY_CVAE_CHECKPOINT_PATH,
    XRAY_CVAE_EMBED_DIM,
    XRAY_CVAE_EPOCHS,
    XRAY_CVAE_LATENT_DIM,
    XRAY_CVAE_LEARNING_RATE,
    XRAY_CVAE_METRICS_PATH,
    XRAY_CVAE_RECONSTRUCTIONS_PATH,
    XRAY_CVAE_SAMPLES_PATH,
    XRAY_IMAGE_SIZE,
    XRAY_NUM_CLASSES,
    XRAY_SPLITS_DIR,
)
from models import CVAEXRay
from scripts.common import seed_everything


def cvae_loss(reconstruction, x, mu, logvar):
    reconstruction_loss = nn.functional.mse_loss(reconstruction, x, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction_loss + kl_loss, reconstruction_loss, kl_loss


def load_split(name: str):
    path = XRAY_SPLITS_DIR / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python scripts/prepare_xray.py` first."
        )
    blob = torch.load(path)
    return TensorDataset(blob["images"], blob["labels"])


def save_reconstruction_figure(model, dataset, device, out_path: Path):
    model.eval()
    # Pick the first 8 images across both classes if available.
    images = torch.stack([dataset[i][0] for i in range(min(8, len(dataset)))])
    labels = torch.stack([dataset[i][1] for i in range(min(8, len(dataset)))])
    with torch.no_grad():
        recon, _, _ = model(images.to(device), labels.to(device))
    recon = recon.cpu()
    n = images.size(0)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))
    for i in range(n):
        axes[0, i].imshow(images[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(XRAY_CLASS_NAMES[int(labels[i])], fontsize=8)
        axes[0, i].axis("off")
        axes[1, i].imshow(recon[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("real", fontsize=10)
    axes[1, 0].set_ylabel("recon", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_samples_figure(model, device, out_path: Path, per_class: int = 8):
    model.eval()
    rows = []
    with torch.no_grad():
        for cls in range(XRAY_NUM_CLASSES):
            z = torch.randn(per_class, model.latent_dim, device=device)
            y = torch.full((per_class,), cls, dtype=torch.long, device=device)
            rows.append(model.decode(z, y).cpu())
    fig, axes = plt.subplots(XRAY_NUM_CLASSES, per_class, figsize=(2 * per_class, 2 * XRAY_NUM_CLASSES))
    for r, row in enumerate(rows):
        for c in range(per_class):
            ax = axes[r, c] if XRAY_NUM_CLASSES > 1 else axes[c]
            ax.imshow(row[c, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if c == 0:
                ax.set_title(XRAY_CLASS_NAMES[r], fontsize=10, loc="left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    seed_everything()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = load_split("train")
    val_ds = load_split("val")

    workers = NUM_WORKERS if NUM_WORKERS else 0
    loader = DataLoader(
        train_ds,
        batch_size=XRAY_CVAE_BATCH_SIZE,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        f"Training set: {len(train_ds)} images, batch size {XRAY_CVAE_BATCH_SIZE}, "
        f"{XRAY_CVAE_EPOCHS} epochs"
    )

    model = CVAEXRay(
        image_size=XRAY_IMAGE_SIZE,
        latent_dim=XRAY_CVAE_LATENT_DIM,
        num_classes=XRAY_NUM_CLASSES,
        embed_dim=XRAY_CVAE_EMBED_DIM,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=XRAY_CVAE_LEARNING_RATE)

    rows = [["epoch", "loss", "reconstruction_loss", "kl_loss", "seconds"]]
    started_at = time.time()

    for epoch in range(1, XRAY_CVAE_EPOCHS + 1):
        model.train()
        epoch_start = time.time()
        totals = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0}
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            recon, mu, logvar = model(x, y)
            loss, recon_loss, kl_loss = cvae_loss(recon, x, mu, logvar)
            loss.backward()
            optimizer.step()
            totals["loss"] += loss.item()
            totals["reconstruction"] += recon_loss.item()
            totals["kl"] += kl_loss.item()

        n = len(loader.dataset)
        elapsed = time.time() - epoch_start
        rows.append(
            [
                epoch,
                totals["loss"] / n,
                totals["reconstruction"] / n,
                totals["kl"] / n,
                round(elapsed, 1),
            ]
        )
        print(
            f"Epoch {epoch}/{XRAY_CVAE_EPOCHS} "
            f"loss={rows[-1][1]:.4f} recon={rows[-1][2]:.4f} kl={rows[-1][3]:.4f} "
            f"({elapsed:.1f}s)"
        )

        if epoch % 5 == 0 or epoch == XRAY_CVAE_EPOCHS:
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "image_size": XRAY_IMAGE_SIZE,
                    "latent_dim": XRAY_CVAE_LATENT_DIM,
                    "num_classes": XRAY_NUM_CLASSES,
                    "embed_dim": XRAY_CVAE_EMBED_DIM,
                    "epoch": epoch,
                },
                XRAY_CVAE_CHECKPOINT_PATH,
            )

    total_time = time.time() - started_at
    print(f"Total training time: {total_time / 60:.1f} min")

    with XRAY_CVAE_METRICS_PATH.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"Saved metrics to {XRAY_CVAE_METRICS_PATH}")
    print(f"Saved checkpoint to {XRAY_CVAE_CHECKPOINT_PATH}")

    save_reconstruction_figure(model, val_ds, device, XRAY_CVAE_RECONSTRUCTIONS_PATH)
    save_samples_figure(model, device, XRAY_CVAE_SAMPLES_PATH)
    print(f"Saved figures to {XRAY_CVAE_RECONSTRUCTIONS_PATH} and {XRAY_CVAE_SAMPLES_PATH}")


if __name__ == "__main__":
    main()
