"""Compute FID between real X-rays and CVAE-generated samples.

FID (Frechet Inception Distance) is a standard quantitative image-quality
metric. Smaller is better. We pass both the real validation X-rays and a set
of CVAE samples through a pretrained InceptionV3 (feature layer, 2048-dim),
collect per-group mean and covariance, and compute
    FID = ||mu_r - mu_g||^2 + Tr(Sig_r + Sig_g - 2*sqrt(Sig_r @ Sig_g))

For CVAE evaluation we compute FID three times:
  - real_vs_real (split the real set in half; a sanity-check baseline)
  - real_vs_cvae
  - real_vs_denoised_cvae  (if the denoiser checkpoint is present)

Writes a CSV at XRAY_FID_METRICS_PATH.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import inception_v3, Inception_V3_Weights

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    RESULTS_DIR,
    XRAY_CVAE_CHECKPOINT_PATH,
    XRAY_CVAE_EMBED_DIM,
    XRAY_CVAE_LATENT_DIM,
    XRAY_DENOISER_BASE_CHANNELS,
    XRAY_DENOISER_CHECKPOINT_PATH,
    XRAY_FID_BATCH_SIZE,
    XRAY_FID_METRICS_PATH,
    XRAY_FID_NUM_SAMPLES,
    XRAY_IMAGE_SIZE,
    XRAY_NUM_CLASSES,
    XRAY_SPLITS_DIR,
)
from models import CVAEXRay, UNetDenoiser
from scripts.common import seed_everything


def _load_inception(device):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    net = inception_v3(weights=weights, aux_logits=True)
    net.fc = torch.nn.Identity()  # expose the 2048-dim pool features
    net.eval().to(device)
    return net


def _to_inception_input(x: torch.Tensor) -> torch.Tensor:
    """Convert 1-channel [0,1] X-ray to 3-channel 299x299 normalized ImageNet input."""
    if x.size(1) == 1:
        x = x.repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def extract_features(images: torch.Tensor, inception, device, batch_size: int) -> np.ndarray:
    feats = []
    for start in range(0, images.size(0), batch_size):
        batch = images[start:start + batch_size].to(device)
        batch = _to_inception_input(batch)
        f = inception(batch)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def _sqrtm_sym(matrix: np.ndarray) -> np.ndarray:
    """Matrix sqrt via eigendecomposition; input must be symmetric PSD-ish."""
    sym = (matrix + matrix.T) / 2.0
    vals, vecs = np.linalg.eigh(sym)
    vals = np.clip(vals, 0.0, None)
    return (vecs * np.sqrt(vals)) @ vecs.T


def fid_score(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    mu_a = feat_a.mean(axis=0)
    mu_b = feat_b.mean(axis=0)
    sig_a = np.cov(feat_a, rowvar=False)
    sig_b = np.cov(feat_b, rowvar=False)
    diff = mu_a - mu_b
    product = sig_a @ sig_b
    sqrt_product = _sqrtm_sym(product)
    return float(diff @ diff + np.trace(sig_a + sig_b - 2.0 * sqrt_product))


def load_real_pool(n: int) -> torch.Tensor:
    """Combine train + val + test to get at least `n` real X-rays."""
    pools = []
    for split in ("train", "val", "test"):
        p = XRAY_SPLITS_DIR / f"{split}.pt"
        if p.exists():
            pools.append(torch.load(p)["images"])
    if not pools:
        raise FileNotFoundError("No X-ray splits found. Run prepare_xray.py first.")
    all_real = torch.cat(pools, dim=0)
    perm = torch.randperm(all_real.size(0))
    return all_real[perm[:n]]


def _load_cvae(device):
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


def _load_denoiser(device):
    if not XRAY_DENOISER_CHECKPOINT_PATH.exists():
        return None
    blob = torch.load(XRAY_DENOISER_CHECKPOINT_PATH, map_location=device)
    model = UNetDenoiser(
        in_channels=1,
        base_channels=blob.get("base_channels", XRAY_DENOISER_BASE_CHANNELS),
    ).to(device)
    model.load_state_dict(blob["model_state"])
    model.eval()
    return model


@torch.no_grad()
def sample_cvae(cvae, n: int, device, denoiser=None) -> torch.Tensor:
    per_class = n // XRAY_NUM_CLASSES
    chunks = []
    for cls in range(XRAY_NUM_CLASSES):
        z = torch.randn(per_class, cvae.latent_dim, device=device)
        y = torch.full((per_class,), cls, dtype=torch.long, device=device)
        batch = cvae.decode(z, y)
        if denoiser is not None:
            batch = denoiser(batch)
        chunks.append(batch.cpu())
    return torch.cat(chunks, dim=0)


def main():
    seed_everything()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not XRAY_CVAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing CVAE checkpoint {XRAY_CVAE_CHECKPOINT_PATH}")

    print(f"Loading InceptionV3 (first run may download ~100MB)...")
    inception = _load_inception(device)

    n = XRAY_FID_NUM_SAMPLES
    print(f"Sampling {n} real X-rays and {n} CVAE samples...")
    real = load_real_pool(2 * n)  # need 2n for the real-vs-real baseline
    real_a = real[:n]
    real_b = real[n:2 * n]

    cvae = _load_cvae(device)
    gen = sample_cvae(cvae, n, device)

    denoiser = _load_denoiser(device)

    print("Extracting InceptionV3 features for real pool A...")
    f_real_a = extract_features(real_a, inception, device, XRAY_FID_BATCH_SIZE)
    print("Extracting features for real pool B...")
    f_real_b = extract_features(real_b, inception, device, XRAY_FID_BATCH_SIZE)
    print("Extracting features for CVAE samples...")
    f_gen = extract_features(gen, inception, device, XRAY_FID_BATCH_SIZE)

    rows = [["comparison", "n_a", "n_b", "fid"]]

    fid_rr = fid_score(f_real_a, f_real_b)
    rows.append(["real_vs_real", n, n, fid_rr])
    print(f"FID real_vs_real:        {fid_rr:.3f}  (sanity baseline)")

    fid_rc = fid_score(f_real_a, f_gen)
    rows.append(["real_vs_cvae", n, n, fid_rc])
    print(f"FID real_vs_cvae:        {fid_rc:.3f}")

    if denoiser is not None:
        print("Sampling denoised CVAE and extracting features...")
        gen_d = sample_cvae(cvae, n, device, denoiser=denoiser)
        f_gen_d = extract_features(gen_d, inception, device, XRAY_FID_BATCH_SIZE)
        fid_rd = fid_score(f_real_a, f_gen_d)
        rows.append(["real_vs_denoised_cvae", n, n, fid_rd])
        print(f"FID real_vs_denoised:    {fid_rd:.3f}")
    else:
        print("Denoiser checkpoint missing; skipping denoised comparison.")

    with XRAY_FID_METRICS_PATH.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"Saved FID results to {XRAY_FID_METRICS_PATH}")


if __name__ == "__main__":
    main()
