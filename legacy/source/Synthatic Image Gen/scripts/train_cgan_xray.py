"""Train the conditional DCGAN on chest X-rays.

Standard DCGAN recipe: Adam (beta1=0.5), label smoothing on reals, BCE loss,
discriminator and generator alternating one step each. Images are rescaled to
[-1, 1] for training (generator ends in tanh), converted back to [0, 1] for
sampling and figures.

Writes per-epoch D/G losses to XRAY_CGAN_METRICS_PATH, a checkpoint to
XRAY_CGAN_CHECKPOINT_PATH, and a class-conditioned sample grid to
XRAY_CGAN_SAMPLES_PATH.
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
    XRAY_CGAN_BATCH_SIZE,
    XRAY_CGAN_BETA1,
    XRAY_CGAN_CHECKPOINT_PATH,
    XRAY_CGAN_EMBED_DIM,
    XRAY_CGAN_EPOCHS,
    XRAY_CGAN_LABEL_SMOOTH,
    XRAY_CGAN_LR_D,
    XRAY_CGAN_LR_G,
    XRAY_CGAN_METRICS_PATH,
    XRAY_CGAN_NOISE_DIM,
    XRAY_CGAN_SAMPLES_PATH,
    XRAY_CLASS_NAMES,
    XRAY_IMAGE_SIZE,
    XRAY_NUM_CLASSES,
    XRAY_SPLITS_DIR,
)
from models import CGANDiscriminator, CGANGenerator
from scripts.common import seed_everything


def load_split(name: str) -> TensorDataset:
    blob = torch.load(XRAY_SPLITS_DIR / f"{name}.pt")
    return TensorDataset(blob["images"], blob["labels"])


def save_sample_figure(generator, device, out_path: Path, per_class: int = 8):
    generator.eval()
    rows = []
    with torch.no_grad():
        for cls in range(XRAY_NUM_CLASSES):
            rows.append(generator.sample(per_class, cls, device).cpu())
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
    workers = NUM_WORKERS if NUM_WORKERS else 0
    loader = DataLoader(
        train_ds,
        batch_size=XRAY_CGAN_BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Train set: {len(train_ds)} images, batch {XRAY_CGAN_BATCH_SIZE}, {XRAY_CGAN_EPOCHS} epochs")

    G = CGANGenerator(
        image_size=XRAY_IMAGE_SIZE,
        noise_dim=XRAY_CGAN_NOISE_DIM,
        num_classes=XRAY_NUM_CLASSES,
        embed_dim=XRAY_CGAN_EMBED_DIM,
    ).to(device)
    D = CGANDiscriminator(
        image_size=XRAY_IMAGE_SIZE,
        num_classes=XRAY_NUM_CLASSES,
        embed_dim=XRAY_CGAN_EMBED_DIM,
    ).to(device)
    opt_g = optim.Adam(G.parameters(), lr=XRAY_CGAN_LR_G, betas=(XRAY_CGAN_BETA1, 0.999))
    opt_d = optim.Adam(D.parameters(), lr=XRAY_CGAN_LR_D, betas=(XRAY_CGAN_BETA1, 0.999))
    bce = nn.BCEWithLogitsLoss()

    rows = [["epoch", "d_loss", "g_loss", "d_real_mean", "d_fake_mean", "seconds"]]
    started_at = time.time()

    for epoch in range(1, XRAY_CGAN_EPOCHS + 1):
        epoch_start = time.time()
        d_running = g_running = 0.0
        d_real_m = d_fake_m = 0.0
        n_batches = 0

        for x, y in loader:
            bs = x.size(0)
            x = x.to(device, non_blocking=True) * 2.0 - 1.0  # [0,1] -> [-1,1]
            y = y.to(device, non_blocking=True)

            # --- Train D ---
            opt_d.zero_grad()
            real_scores = D(x, y)
            real_targets = torch.full((bs,), XRAY_CGAN_LABEL_SMOOTH, device=device)
            d_loss_real = bce(real_scores, real_targets)

            z = torch.randn(bs, XRAY_CGAN_NOISE_DIM, device=device)
            fake_labels = torch.randint(0, XRAY_NUM_CLASSES, (bs,), device=device)
            fake = G(z, fake_labels)
            fake_scores = D(fake.detach(), fake_labels)
            fake_targets = torch.zeros(bs, device=device)
            d_loss_fake = bce(fake_scores, fake_targets)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            opt_d.step()

            # --- Train G ---
            opt_g.zero_grad()
            z = torch.randn(bs, XRAY_CGAN_NOISE_DIM, device=device)
            fake_labels = torch.randint(0, XRAY_NUM_CLASSES, (bs,), device=device)
            fake = G(z, fake_labels)
            g_scores = D(fake, fake_labels)
            g_targets = torch.ones(bs, device=device)
            g_loss = bce(g_scores, g_targets)
            g_loss.backward()
            opt_g.step()

            d_running += d_loss.item()
            g_running += g_loss.item()
            d_real_m += torch.sigmoid(real_scores).mean().item()
            d_fake_m += torch.sigmoid(fake_scores).mean().item()
            n_batches += 1

        elapsed = time.time() - epoch_start
        rows.append([
            epoch,
            d_running / n_batches,
            g_running / n_batches,
            d_real_m / n_batches,
            d_fake_m / n_batches,
            round(elapsed, 1),
        ])
        print(
            f"Epoch {epoch}/{XRAY_CGAN_EPOCHS} "
            f"D={rows[-1][1]:.4f} G={rows[-1][2]:.4f}  "
            f"D(real)={rows[-1][3]:.3f} D(fake)={rows[-1][4]:.3f}  ({elapsed:.1f}s)"
        )

        if epoch % 5 == 0 or epoch == XRAY_CGAN_EPOCHS:
            torch.save(
                {
                    "generator_state": G.state_dict(),
                    "discriminator_state": D.state_dict(),
                    "image_size": XRAY_IMAGE_SIZE,
                    "noise_dim": XRAY_CGAN_NOISE_DIM,
                    "num_classes": XRAY_NUM_CLASSES,
                    "embed_dim": XRAY_CGAN_EMBED_DIM,
                    "epoch": epoch,
                },
                XRAY_CGAN_CHECKPOINT_PATH,
            )

    total = time.time() - started_at
    print(f"Total training time: {total / 60:.1f} min")

    with XRAY_CGAN_METRICS_PATH.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"Saved metrics to {XRAY_CGAN_METRICS_PATH}")
    print(f"Saved checkpoint to {XRAY_CGAN_CHECKPOINT_PATH}")

    save_sample_figure(G, device, XRAY_CGAN_SAMPLES_PATH)
    print(f"Saved samples figure to {XRAY_CGAN_SAMPLES_PATH}")


if __name__ == "__main__":
    main()
