"""Apply the trained U-Net denoiser.

Two outputs:
  1) `XRAY_DENOISER_FIGURE_PATH` — a (clean / noisy / denoised) grid for 6 real
     validation X-rays, so you can visually confirm the denoiser is doing work.
  2) `XRAY_DENOISED_CVAE_FIGURE_PATH` — class-conditioned CVAE samples before
     and after passing through the denoiser.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    FIGURES_DIR,
    XRAY_CLASS_NAMES,
    XRAY_CVAE_CHECKPOINT_PATH,
    XRAY_CVAE_EMBED_DIM,
    XRAY_CVAE_LATENT_DIM,
    XRAY_DENOISED_CVAE_FIGURE_PATH,
    XRAY_DENOISER_BASE_CHANNELS,
    XRAY_DENOISER_CHECKPOINT_PATH,
    XRAY_DENOISER_FIGURE_PATH,
    XRAY_DENOISER_GAUSSIAN_STD,
    XRAY_DENOISER_POISSON_SCALE,
    XRAY_IMAGE_SIZE,
    XRAY_NUM_CLASSES,
    XRAY_SPLITS_DIR,
)
from models import CVAEXRay, UNetDenoiser
from scripts.common import seed_everything
from scripts.noise_utils import add_xray_noise, psnr, ssim


def load_denoiser(device):
    if not XRAY_DENOISER_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Missing denoiser checkpoint {XRAY_DENOISER_CHECKPOINT_PATH}. "
            "Run `python scripts/train_denoiser.py` first."
        )
    blob = torch.load(XRAY_DENOISER_CHECKPOINT_PATH, map_location=device)
    model = UNetDenoiser(
        in_channels=1,
        base_channels=blob.get("base_channels", XRAY_DENOISER_BASE_CHANNELS),
    ).to(device)
    model.load_state_dict(blob["model_state"])
    model.eval()
    return model


def load_cvae(device):
    if not XRAY_CVAE_CHECKPOINT_PATH.exists():
        return None
    blob = torch.load(XRAY_CVAE_CHECKPOINT_PATH, map_location=device)
    model = CVAEXRay(
        image_size=blob.get("image_size", XRAY_IMAGE_SIZE),
        latent_dim=blob.get("latent_dim", XRAY_CVAE_LATENT_DIM),
        num_classes=blob.get("num_classes", XRAY_NUM_CLASSES),
        embed_dim=blob.get("embed_dim", XRAY_CVAE_EMBED_DIM),
    ).to(device)
    model.load_state_dict(blob["model_state"])
    model.eval()
    return model


def save_real_before_after(denoiser, device, out_path: Path, n: int = 6):
    val_blob = torch.load(XRAY_SPLITS_DIR / "val.pt")
    images = val_blob["images"][:n]
    labels = val_blob["labels"][:n]
    noisy = add_xray_noise(images, XRAY_DENOISER_GAUSSIAN_STD, XRAY_DENOISER_POISSON_SCALE)
    with torch.no_grad():
        denoised = denoiser(noisy.to(device)).cpu()

    p_n = psnr(noisy, images)
    s_n = ssim(noisy, images)
    p_d = psnr(denoised, images)
    s_d = ssim(denoised, images)
    print(f"Real X-rays: noisy PSNR={p_n:.2f} SSIM={s_n:.3f} -> "
          f"denoised PSNR={p_d:.2f} SSIM={s_d:.3f}")

    fig, axes = plt.subplots(3, n, figsize=(2.2 * n, 6.6))
    for i in range(n):
        axes[0, i].imshow(images[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(XRAY_CLASS_NAMES[int(labels[i])], fontsize=8)
        axes[1, i].imshow(noisy[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[2, i].imshow(denoised[i, 0], cmap="gray", vmin=0, vmax=1)
        for r in range(3):
            axes[r, i].axis("off")
    axes[0, 0].set_ylabel("clean", fontsize=10)
    axes[1, 0].set_ylabel("noisy", fontsize=10)
    axes[2, 0].set_ylabel("denoised", fontsize=10)
    fig.suptitle(
        f"X-ray denoiser  noisy PSNR {p_n:.1f}/SSIM {s_n:.2f}  ->  "
        f"denoised PSNR {p_d:.1f}/SSIM {s_d:.2f}",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_cvae_before_after(cvae, denoiser, device, out_path: Path, per_class: int = 6):
    with torch.no_grad():
        samples_by_class = []
        for cls in range(XRAY_NUM_CLASSES):
            z = torch.randn(per_class, cvae.latent_dim, device=device)
            y = torch.full((per_class,), cls, dtype=torch.long, device=device)
            samples_by_class.append(cvae.decode(z, y))
        samples = torch.cat(samples_by_class, dim=0)  # [NUM_CLASSES*per_class, 1, H, W]
        denoised = denoiser(samples)

    samples = samples.cpu()
    denoised = denoised.cpu()
    rows = 2 * XRAY_NUM_CLASSES
    fig, axes = plt.subplots(rows, per_class, figsize=(2.2 * per_class, 2.2 * rows))
    for cls in range(XRAY_NUM_CLASSES):
        row_raw = 2 * cls
        row_den = 2 * cls + 1
        for c in range(per_class):
            idx = cls * per_class + c
            axes[row_raw, c].imshow(samples[idx, 0], cmap="gray", vmin=0, vmax=1)
            axes[row_raw, c].axis("off")
            axes[row_den, c].imshow(denoised[idx, 0], cmap="gray", vmin=0, vmax=1)
            axes[row_den, c].axis("off")
        axes[row_raw, 0].set_title(f"{XRAY_CLASS_NAMES[cls]} (raw CVAE)", fontsize=9, loc="left")
        axes[row_den, 0].set_title(f"{XRAY_CLASS_NAMES[cls]} (denoised)", fontsize=9, loc="left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    seed_everything()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    denoiser = load_denoiser(device)
    save_real_before_after(denoiser, device, XRAY_DENOISER_FIGURE_PATH)
    print(f"Saved {XRAY_DENOISER_FIGURE_PATH}")

    cvae = load_cvae(device)
    if cvae is None:
        print("CVAE checkpoint missing; skipping synthetic-sample denoising figure.")
        return
    save_cvae_before_after(cvae, denoiser, device, XRAY_DENOISED_CVAE_FIGURE_PATH)
    print(f"Saved {XRAY_DENOISED_CVAE_FIGURE_PATH}")


if __name__ == "__main__":
    main()
