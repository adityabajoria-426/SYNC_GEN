# Chest X-Ray Pneumonia Pipeline

This is the medical-domain extension of the project. It reuses the same
pipeline shape as the CIFAR-10 V1/V2 work (prepare → train → generate →
evaluate → downstream CNN comparison) but on real chest X-rays, with an
added U-Net denoiser stage.

**This is a research prototype, not a diagnostic tool. Do not use any output here for clinical decisions.**

## What it does

1. Loads the Kaggle "Chest X-Ray Images (Pneumonia)" dataset (Kermany/Mooney).
2. Trains a class-conditioned VAE (`CVAEXRay`) on 128×128 grayscale X-rays, class = NORMAL or PNEUMONIA.
3. Trains a U-Net denoiser self-supervised: adds Gaussian + Poisson noise to clean X-rays, learns to invert it.
4. Runs the denoiser on real noisy X-rays and on the raw CVAE samples; reports PSNR / SSIM; saves before/after figures.
5. Compares a small CNN three ways on a held-out test set: real only, real + raw CVAE synthetic, real + denoised CVAE synthetic.

## Dataset download (one-time)

The dataset is free from Kaggle (~1.2 GB).

1. Create a Kaggle account at <https://www.kaggle.com/account/login> if you don't have one.
2. Open <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia> and press **Download**.
3. Extract the archive. You should end up with a `chest_xray/` folder containing `train/`, `val/`, `test/` and under each, `NORMAL/` and `PNEUMONIA/`.
4. Place that `chest_xray/` folder inside this repo at `data/raw/chest_xray/`. The final layout should be:

```
data/raw/chest_xray/
    train/NORMAL/*.jpeg
    train/PNEUMONIA/*.jpeg
    val/NORMAL/*.jpeg
    val/PNEUMONIA/*.jpeg
    test/NORMAL/*.jpeg
    test/PNEUMONIA/*.jpeg
```

The exact folder names (`NORMAL`, `PNEUMONIA`) must match — `prepare_xray.py` reads them directly.

## Install extra dependency

`prepare_xray.py` reads JPEGs with Pillow, which torchvision already pulls in. Nothing new to install.

## Run order

Activate the venv first (same one used for V1/V2):

```powershell
venv\Scripts\Activate.ps1
```

Then, in order:

```powershell
python scripts/prepare_xray.py
python scripts/train_cvae_xray.py
python scripts/train_denoiser.py
python scripts/denoise.py
python scripts/train_cnn_compare_xray.py
```

### What each step produces

| Step | Writes |
|---|---|
| `prepare_xray.py` | `data/splits/xray/{train,val,test}.pt` |
| `train_cvae_xray.py` | `checkpoints/cvae_xray.pt`, `results/xray_cvae_metrics.csv`, two figures in `results/figures/` |
| `train_denoiser.py` | `checkpoints/denoiser_xray.pt`, `results/xray_denoiser_metrics.csv` |
| `denoise.py` | `results/figures/xray_denoiser_before_after.png`, `results/figures/xray_cvae_denoised_samples.png` |
| `train_cnn_compare_xray.py` | `results/xray_cnn_comparison.csv` |

Timings on a modern laptop CPU (per-class cap 1500, so ~3,000 images):
- `prepare_xray.py`: 1-2 min
- `train_cvae_xray.py` (25 epochs): 30-60 min
- `train_denoiser.py` (20 epochs): 20-45 min
- `denoise.py`: under a minute
- `train_cnn_compare_xray.py` (3 runs × 5 epochs): 15-25 min

On a Colab GPU the whole chain runs in well under half an hour.

## Config knobs

All in `config.py`, under the `V3 X-ray` block:

- `XRAY_PER_CLASS_CAP` — per-class image cap, keeps the set balanced (Kaggle set is ~3× biased toward PNEUMONIA). Lower it for a fast dry run.
- `XRAY_IMAGE_SIZE` — 128 by default. Keep divisible by 16 (the CVAE has 4 stride-2 blocks).
- `XRAY_DENOISER_GAUSSIAN_STD`, `XRAY_DENOISER_POISSON_SCALE` — strength of the synthetic noise during denoiser training and evaluation.
- `XRAY_CNN_SYNTHETIC_AUGMENT_SIZE` — how many CVAE samples to add in the "real + synthetic" runs.

## How the denoiser is trained

Self-supervised. Each step:
1. Take a batch of **clean** X-rays.
2. Add Gaussian read-noise (σ ≈ 0.08 on the [0, 1] pixel scale) and Poisson shot-noise (effective photon count ≈ 30 / pixel).
3. Feed the noisy image to the U-Net.
4. Regress against the clean image (MSE).

No extra labels needed. The validation noisy copy is fixed with a seed so per-epoch PSNR/SSIM numbers are directly comparable across epochs.

## Honest limitations

- The CVAE at this resolution still produces soft, over-smoothed samples. That's expected — a VAE's reconstruction loss blurs. A GAN or a diffusion head on the same encoder would sharpen them; that's the next step, not this one.
- The denoiser is trained on *synthetic* noise. A real clinical denoiser would need paired low-dose / standard-dose scans, which this public dataset does not provide. The PSNR/SSIM numbers measure how well the model recovers from synthetic noise, not from real sensor noise.
- The "real + synthetic" CNN comparison is a methodology check (same architecture, same seed, same test set) — it answers "did adding synthetic images help?", not "is this a good pneumonia classifier".
- **Nothing in this pipeline is validated for medical use.**

## Files added by this pipeline

- `config.py` — new `V3 X-ray` block (CIFAR config left untouched).
- `scripts/prepare_xray.py`
- `scripts/noise_utils.py`
- `scripts/train_cvae_xray.py`
- `scripts/train_denoiser.py`
- `scripts/denoise.py`
- `scripts/train_cnn_compare_xray.py`
- `models/cvae_xray.py` (registered in `models/__init__.py` as `CVAEXRay`)
- `models/denoiser.py` (registered in `models/__init__.py` as `UNetDenoiser`)

## V3+ additions

Four extensions on top of the base pipeline, independent of each other — the
checkpoints they rely on come from the five commands above:

### FID score for the CVAE

```powershell
python scripts/fid_xray.py
```

Computes three FID numbers (lower is better) and writes
`results/xray_fid.csv`:
- `real_vs_real` — split the real pool in half, FID should be small; a sanity
  baseline.
- `real_vs_cvae` — the actual CVAE sample quality.
- `real_vs_denoised_cvae` — same, after passing samples through the denoiser.

First run downloads InceptionV3 weights (~100 MB). On CPU, the whole script
takes 5-10 min on 1,000 samples per group.

### Conditional DCGAN (sharper synthetic X-rays)

```powershell
python scripts/train_cgan_xray.py
```

Trains a class-conditional DCGAN on the same train split. Writes
`checkpoints/cgan_xray.pt`, `results/xray_cgan_metrics.csv`, and a sample
grid at `results/figures/xray_cgan_samples_by_class.png`. 30 epochs; ~1-2 h
on CPU, well under 10 min on a Colab GPU. The payoff: sharper edges than the
CVAE, at the cost of some class diversity.

### Low-data CNN comparison

Edit `config.py` and set `XRAY_CNN_REAL_CAP = 500` (or any small per-class
cap). Then rerun:

```powershell
python scripts/train_cnn_compare_xray.py
```

This caps the real training set so the three-way comparison runs in the
regime where real data isn't enough to saturate the CNN — the regime where
synthetic augmentation has a chance to earn its place.

### Live demo (X-ray mode)

```powershell
npm run frontend:build
npm run api:dev
```

Open `http://127.0.0.1:8000`, switch to the **Chest X-ray** tab, pick NORMAL
or PNEUMONIA, toggle the denoiser on/off, and press **Generate**. The API
also exposes:
- `GET /api/health` — reports which checkpoints are loaded.
- `POST /api/xray/generate` — body `{"class_name": "PNEUMONIA", "denoise": true}`.
- `POST /api/generate` — the original CIFAR endpoint (unchanged).

## New files added by this version

Beyond the base pipeline files listed above:

- `scripts/fid_xray.py`
- `scripts/train_cgan_xray.py`
- `models/cgan_xray.py` (registered as `CGANGenerator` and `CGANDiscriminator`)
- `config.py` — new `XRAY_CGAN_*`, `XRAY_FID_*`, and `XRAY_CNN_REAL_CAP` settings
- `api/server.py` — extended with X-ray endpoints
- `frontend/src/App.tsx` + `styles.css` — mode switch + denoise toggle
- `XRAY_REVIEW_GUIDE.md` — faculty-ready write-up of this run's results
