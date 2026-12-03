import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    CIFAR_CLASS_NAMES,
    CVAE_CHECKPOINT_PATH,
    CVAE_EMBED_DIM,
    CVAE_LATENT_DIM,
    CVAE_NUM_CLASSES,
    CVAE_RECONSTRUCTIONS_PATH,
    CVAE_SAMPLES_BY_CLASS_PATH,
    FIGURES_DIR,
)
from models import CVAE
from scripts.common import load_cifar10, seed_everything


SAMPLES_PER_CLASS = 8


def _load_model(device):
    if not CVAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "Run python scripts/train_cvae.py before generating class-conditioned samples."
        )
    checkpoint = torch.load(CVAE_CHECKPOINT_PATH, map_location=device)
    model = CVAE(
        latent_dim=checkpoint.get("latent_dim", CVAE_LATENT_DIM),
        num_classes=checkpoint.get("num_classes", CVAE_NUM_CLASSES),
        embed_dim=checkpoint.get("embed_dim", CVAE_EMBED_DIM),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def _save_class_grid(model, device):
    """Row per class, SAMPLES_PER_CLASS columns per row, class name on the left."""
    all_images = []
    with torch.no_grad():
        for class_idx in range(CVAE_NUM_CLASSES):
            z = torch.randn(SAMPLES_PER_CLASS, model.latent_dim, device=device)
            labels = torch.full((SAMPLES_PER_CLASS,), class_idx, dtype=torch.long, device=device)
            generated = model.decode(z, labels).cpu().clamp(0, 1)
            all_images.append(generated)

    stacked = torch.cat(all_images, dim=0)
    grid = make_grid(stacked, nrow=SAMPLES_PER_CLASS, padding=2)

    figure, axis = plt.subplots(figsize=(SAMPLES_PER_CLASS + 3, CVAE_NUM_CLASSES + 1))
    axis.imshow(grid.permute(1, 2, 0).numpy())
    axis.set_xticks([])
    axis.set_yticks([
        (32 + 2) * i + 32 // 2 + 1 for i in range(CVAE_NUM_CLASSES)
    ])
    axis.set_yticklabels(CIFAR_CLASS_NAMES, fontsize=11)
    axis.set_title("CVAE generated samples — one row per class", fontsize=13, pad=10)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(CVAE_SAMPLES_BY_CLASS_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _save_reconstructions(model, device):
    """Top row real, bottom row reconstructions, using one image per class."""
    seed_everything()
    dataset = load_cifar10(train=False)
    picked = {}
    for image, label in dataset:
        label = int(label)
        if label not in picked:
            picked[label] = image
        if len(picked) == CVAE_NUM_CLASSES:
            break

    ordered = [picked[i] for i in range(CVAE_NUM_CLASSES)]
    labels = torch.tensor(list(range(CVAE_NUM_CLASSES)), dtype=torch.long, device=device)
    x = torch.stack(ordered).to(device)
    with torch.no_grad():
        reconstruction, _, _ = model(x, labels)

    paired = torch.cat([x.cpu(), reconstruction.cpu().clamp(0, 1)], dim=0)
    grid = make_grid(paired, nrow=CVAE_NUM_CLASSES, padding=2)

    figure, axis = plt.subplots(figsize=(CVAE_NUM_CLASSES + 2, 4))
    axis.imshow(grid.permute(1, 2, 0).numpy())
    axis.set_xticks([
        (32 + 2) * i + 32 // 2 + 1 for i in range(CVAE_NUM_CLASSES)
    ])
    axis.set_xticklabels(CIFAR_CLASS_NAMES, fontsize=9, rotation=25, ha="right")
    axis.set_yticks([32 // 2 + 1, 32 + 2 + 32 // 2 + 1])
    axis.set_yticklabels(["real", "recon"], fontsize=10)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("CVAE reconstructions — one per class", fontsize=12, pad=8)
    figure.tight_layout()
    figure.savefig(CVAE_RECONSTRUCTIONS_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    seed_everything()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _load_model(device)
    _save_class_grid(model, device)
    _save_reconstructions(model, device)

    print(f"Saved class grid to {CVAE_SAMPLES_BY_CLASS_PATH}")
    print(f"Saved reconstructions to {CVAE_RECONSTRUCTIONS_PATH}")


if __name__ == "__main__":
    main()
