"""Train the U-Net X-ray denoiser (self-supervised, noise-injected pairs).

Each training step: take a clean X-ray batch, add synthetic Gaussian+Poisson
noise, ask the U-Net to predict the clean image, MSE-regress. Report PSNR
and SSIM on a fixed noisy copy of the validation split.
"""

import csv
import sys
import time
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    CHECKPOINT_DIR,
    NUM_WORKERS,
    RESULTS_DIR,
    XRAY_DENOISER_BASE_CHANNELS,
    XRAY_DENOISER_BATCH_SIZE,
    XRAY_DENOISER_CHECKPOINT_PATH,
    XRAY_DENOISER_EPOCHS,
    XRAY_DENOISER_GAUSSIAN_STD,
    XRAY_DENOISER_LEARNING_RATE,
    XRAY_DENOISER_METRICS_PATH,
    XRAY_DENOISER_POISSON_SCALE,
    XRAY_SPLITS_DIR,
)
from models import UNetDenoiser
from scripts.common import seed_everything
from scripts.noise_utils import add_xray_noise, psnr, ssim


def load_split_images(name: str) -> torch.Tensor:
    path = XRAY_SPLITS_DIR / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python scripts/prepare_xray.py` first."
        )
    return torch.load(path)["images"]


@torch.no_grad()
def eval_denoiser(model, clean: torch.Tensor, noisy: torch.Tensor, device, batch_size: int):
    model.eval()
    preds = []
    for start in range(0, clean.size(0), batch_size):
        batch = noisy[start:start + batch_size].to(device)
        preds.append(model(batch).cpu())
    pred = torch.cat(preds, dim=0)
    return psnr(pred, clean), ssim(pred, clean), psnr(noisy, clean), ssim(noisy, clean)


def main():
    seed_everything()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_clean = load_split_images("train")
    val_clean = load_split_images("val")
    print(f"Train clean: {tuple(train_clean.shape)}; Val clean: {tuple(val_clean.shape)}")

    # Fixed noisy validation set so epoch-to-epoch metrics are directly comparable.
    gen = torch.Generator().manual_seed(123)
    torch.manual_seed(123)
    val_noisy = add_xray_noise(val_clean, XRAY_DENOISER_GAUSSIAN_STD, XRAY_DENOISER_POISSON_SCALE)

    workers = NUM_WORKERS if NUM_WORKERS else 0
    loader = DataLoader(
        TensorDataset(train_clean),
        batch_size=XRAY_DENOISER_BATCH_SIZE,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, epochs {XRAY_DENOISER_EPOCHS}")

    model = UNetDenoiser(in_channels=1, base_channels=XRAY_DENOISER_BASE_CHANNELS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=XRAY_DENOISER_LEARNING_RATE)
    criterion = nn.MSELoss()

    rows = [["epoch", "train_mse", "val_psnr_denoised", "val_ssim_denoised",
             "val_psnr_noisy", "val_ssim_noisy", "seconds"]]
    started_at = time.time()

    for epoch in range(1, XRAY_DENOISER_EPOCHS + 1):
        model.train()
        epoch_start = time.time()
        running = 0.0
        n_pixels = 0
        for (clean,) in loader:
            clean = clean.to(device, non_blocking=True)
            noisy = add_xray_noise(clean, XRAY_DENOISER_GAUSSIAN_STD, XRAY_DENOISER_POISSON_SCALE)
            optimizer.zero_grad()
            pred = model(noisy)
            loss = criterion(pred, clean)
            loss.backward()
            optimizer.step()
            running += loss.item() * clean.numel()
            n_pixels += clean.numel()

        train_mse = running / max(n_pixels, 1)
        psnr_d, ssim_d, psnr_n, ssim_n = eval_denoiser(
            model, val_clean, val_noisy, device, XRAY_DENOISER_BATCH_SIZE
        )
        elapsed = time.time() - epoch_start
        rows.append([epoch, train_mse, psnr_d, ssim_d, psnr_n, ssim_n, round(elapsed, 1)])
        print(
            f"Epoch {epoch}/{XRAY_DENOISER_EPOCHS} "
            f"mse={train_mse:.5f}  "
            f"PSNR noisy->denoised: {psnr_n:.2f} -> {psnr_d:.2f}  "
            f"SSIM: {ssim_n:.3f} -> {ssim_d:.3f}  ({elapsed:.1f}s)"
        )

        if epoch % 5 == 0 or epoch == XRAY_DENOISER_EPOCHS:
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "base_channels": XRAY_DENOISER_BASE_CHANNELS,
                    "gaussian_std": XRAY_DENOISER_GAUSSIAN_STD,
                    "poisson_scale": XRAY_DENOISER_POISSON_SCALE,
                    "epoch": epoch,
                },
                XRAY_DENOISER_CHECKPOINT_PATH,
            )

    total = time.time() - started_at
    print(f"Total training time: {total / 60:.1f} min")

    with XRAY_DENOISER_METRICS_PATH.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"Saved metrics to {XRAY_DENOISER_METRICS_PATH}")
    print(f"Saved checkpoint to {XRAY_DENOISER_CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
