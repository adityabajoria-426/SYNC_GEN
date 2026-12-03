import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import BATCH_SIZE, FIGURES_DIR, LATENT_DIM, SPLITS_DIR, VAE_CHECKPOINT_PATH
from models import VAE
from scripts.common import load_cifar10, make_subset, seed_everything


def save_grid(tensor, path, nrow=8):
    grid = make_grid(tensor.cpu(), nrow=nrow, padding=2)
    plt.figure(figsize=(8, 8))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=160)
    plt.close()


def main():
    seed_everything()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not VAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError("Run python scripts/train_vae.py before generating samples.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(VAE_CHECKPOINT_PATH, map_location=device)
    model = VAE(latent_dim=checkpoint.get("latent_dim", LATENT_DIM)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with torch.no_grad():
        z = torch.randn(64, model.latent_dim, device=device)
        generated = model.decode(z)
        save_grid(generated, FIGURES_DIR / "generated_samples.png")

        splits = json.loads((SPLITS_DIR / "cifar10_v1_splits.json").read_text(encoding="utf-8"))
        val_dataset = make_subset(load_cifar10(train=True), splits["val"][:16])
        x, _ = next(iter(DataLoader(val_dataset, batch_size=BATCH_SIZE)))
        x = x.to(device)
        reconstruction, _, _ = model(x)
        paired = torch.cat([x[:16], reconstruction[:16]], dim=0)
        save_grid(paired, FIGURES_DIR / "reconstructions.png", nrow=8)

    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
