import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import BATCH_SIZE, LATENT_DIM, METRICS_PATH, SPLITS_DIR, VAE_CHECKPOINT_PATH
from models import VAE
from scripts.common import load_cifar10, make_subset, seed_everything


def main():
    seed_everything()
    if not VAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError("Run python scripts/train_vae.py before evaluation.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(VAE_CHECKPOINT_PATH, map_location=device)
    model = VAE(latent_dim=checkpoint.get("latent_dim", LATENT_DIM)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    splits = json.loads((SPLITS_DIR / "cifar10_v1_splits.json").read_text(encoding="utf-8"))
    val_dataset = make_subset(load_cifar10(train=True), splits["val"])
    loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    total_mse = 0.0
    seen = 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            reconstruction, _, _ = model(x)
            total_mse += torch.nn.functional.mse_loss(reconstruction, x, reduction="sum").item()
            seen += x.numel()

    reconstruction_mse = total_mse / seen
    with METRICS_PATH.open("a", newline="", encoding="utf-8") as metrics_file:
        csv.writer(metrics_file).writerow(["reconstruction_mse", reconstruction_mse])

    print(f"Validation reconstruction MSE: {reconstruction_mse:.6f}")


if __name__ == "__main__":
    main()
