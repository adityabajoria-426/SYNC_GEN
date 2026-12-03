# Synthetic Image V1 — Faculty Submission Summary

## What V1 demonstrates

A working end-to-end synthetic image generation pipeline on a laptop CPU: data preparation → VAE training → image generation → quantitative evaluation → downstream utility check. Every stage runs from a single project folder, reads and writes to fixed locations, and can be re-run in order without restructuring anything.

The chain is: CIFAR-10 subset (2,500 images, 70/15/15 split, seeded) → small convolutional VAE (48-dim latent, 15 epochs) → generated + reconstructed image grids → validation reconstruction MSE → real-only vs real+synthetic CNN comparison on a held-out 2,000-image test set.

## V1 results

**VAE training** — total loss dropped from 182.66 (epoch 1) to 82.41 (epoch 15). Both loss components moved in the healthy direction: reconstruction loss fell from 180.11 to 64.21 (the model is learning to encode the images), and KL loss rose from 2.55 to 18.20 (the latent space is being actively used, not collapsing to the prior).

**Validation reconstruction MSE:** 0.0209 (mean squared error per pixel channel, averaged across the 375-image validation subset).

**Downstream CNN comparison** — same small CNN architecture, same optimizer, same 3 epochs, same seed, same 2,000-image test set. Only the training set differs:

| Run | Train size | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|---|
| Real only | 1,750 | 18.85% | 0.132 | 0.190 | 0.125 |
| Real + VAE reconstructions | 2,750 | 20.50% | 0.207 | 0.196 | 0.140 |

Random-guess baseline for 10-class CIFAR is 10%. Both runs beat it, so real learning happened in both. The augmentation lift is +1.65 percentage points accuracy and +0.015 macro F1 — small, as expected at this scale.

**What this proves at V1 scale:** the comparison methodology is fair (identical architecture, seed, and test set), not that VAE-based augmentation delivers a large accuracy gain. A larger, longer-trained VAE on GPU is what would test that claim, and that belongs in V2.

**Evidence files** produced by this run and included in the submission:
- `results/figures/reconstructions.png` — 16 real validation images (top) and their VAE reconstructions (bottom).
- `results/figures/generated_samples.png` — 64 samples decoded from random latent vectors.
- `results/metrics.csv` — per-epoch VAE losses, validation reconstruction MSE, CNN accuracies.
- `results/cnn_comparison.csv` — the comparison table above with full precision/recall/F1.
- `checkpoints/vae.pt` — the trained VAE weights.

## What V1 deliberately does not include

Scoped out on purpose, deferred to V2 on Colab/GPU:

- **GAN and diffusion** — adversarial training and diffusion sampling are far too slow to debug on CPU.
- **FID** — requires running a pretrained Inception network across many images per evaluation, disproportionately expensive at V1 scale.
- **Membership inference / privacy analysis** — the signal is weak even at GPU scale, not worth CPU time here.
- **Robustness corruption suite** — needs multiple trained CNNs across multiple conditions.
- **VLM semantic layer** — irrelevant to proving the core pipeline works.

Deferring these is a scoping choice, not a gap. V1's job is to prove the pipeline runs end-to-end and produces honest evidence. It does.

## V2 plan (one line)

Move to Google Colab with GPU-enabled PyTorch, scale the VAE, add a GAN and a diffusion baseline, and introduce FID plus a privacy analysis so the synthetic images can be judged on both quality and safety.

## How to reproduce

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/train_vae.py
python scripts/generate_samples.py
python scripts/evaluate.py
python scripts/train_cnn_compare.py
```

The first script downloads CIFAR-10 once (~170 MB). Everything after that runs offline. Total wall time on a modern laptop CPU: roughly 1 to 2.5 hours.

## Interactive CVAE Demo

The simplified web interface uses the trained class-conditioned VAE checkpoint to generate a fresh CIFAR-10 image when a user selects a class and presses **Generate**. Build the Vite frontend, then start the local API:

```powershell
npm run frontend:build
```

```powershell
npm run api:dev
```

Open `http://127.0.0.1:8000`, choose a class, and the generated 32 x 32 image will open in a popup.

For the faculty review, see [SECOND_REVIEW_GUIDE.md](</C:/Users/divyp/OneDrive/Desktop/Projects/Synthatic Image Gen/SECOND_REVIEW_GUIDE.md>) for the architecture, code-path explanation, measured outputs, limitations, and literature references.
