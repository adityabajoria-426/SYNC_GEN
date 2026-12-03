"""Shared noise-injection and metric helpers for the denoiser pipeline.

The denoiser is trained self-supervised: we take clean X-rays, add synthetic
noise that mimics real X-ray sensor noise (a mix of Gaussian read-noise and
Poisson shot-noise), and ask the model to recover the clean image.
"""

import torch


def add_xray_noise(
    clean: torch.Tensor,
    gaussian_std: float,
    poisson_scale: float,
) -> torch.Tensor:
    """Return `clean` with simulated X-ray noise added. Values clipped to [0, 1].

    - Gaussian component models electronic read noise.
    - Poisson component models photon-count shot noise; `poisson_scale` sets
      the effective photon count per pixel (higher -> less shot noise).
    """
    # Poisson: sample counts and rescale back.
    poisson = torch.poisson(clean * poisson_scale) / poisson_scale
    gaussian = torch.randn_like(clean) * gaussian_std
    noisy = poisson + gaussian
    return noisy.clamp(0.0, 1.0)


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    import math
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device=None):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    return window_2d.unsqueeze(0).unsqueeze(0)


def ssim(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """Mean SSIM across a batch of single-channel images, shape [N, 1, H, W]."""
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    device = pred.device
    window = _gaussian_window(device=device).to(pred.dtype)

    import torch.nn.functional as F

    mu_p = F.conv2d(pred, window, padding=5)
    mu_t = F.conv2d(target, window, padding=5)
    mu_p2 = mu_p * mu_p
    mu_t2 = mu_t * mu_t
    mu_pt = mu_p * mu_t

    sigma_p2 = F.conv2d(pred * pred, window, padding=5) - mu_p2
    sigma_t2 = F.conv2d(target * target, window, padding=5) - mu_t2
    sigma_pt = F.conv2d(pred * target, window, padding=5) - mu_pt

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    ssim_map = ((2 * mu_pt + c1) * (2 * sigma_pt + c2)) / (
        (mu_p2 + mu_t2 + c1) * (sigma_p2 + sigma_t2 + c2)
    )
    return ssim_map.mean().item()
