"""Downstream utility: does the CVAE (and the denoised CVAE) help a classifier?

Trains the same small CNN three ways and compares on the held-out X-ray test
set:
  - real only
  - real + raw CVAE synthetic samples
  - real + CVAE samples passed through the U-Net denoiser

Writes a CSV at XRAY_CNN_COMPARISON_PATH with accuracy, macro precision/recall/F1.
"""

import csv
import sys
from pathlib import Path

import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    RESULTS_DIR,
    XRAY_CLASS_NAMES,
    XRAY_CNN_COMPARISON_PATH,
    XRAY_CNN_EPOCHS,
    XRAY_CNN_REAL_CAP,
    XRAY_CNN_SYNTHETIC_AUGMENT_SIZE,
    XRAY_CVAE_CHECKPOINT_PATH,
    XRAY_CVAE_EMBED_DIM,
    XRAY_CVAE_LATENT_DIM,
    XRAY_DENOISER_BASE_CHANNELS,
    XRAY_DENOISER_CHECKPOINT_PATH,
    XRAY_IMAGE_SIZE,
    XRAY_NUM_CLASSES,
    XRAY_SPLITS_DIR,
)
from models import CVAEXRay, UNetDenoiser
from scripts.common import seed_everything


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int, image_size: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        h = image_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * h * h, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_split(name: str) -> TensorDataset:
    blob = torch.load(XRAY_SPLITS_DIR / f"{name}.pt")
    return TensorDataset(blob["images"], blob["labels"])


@torch.no_grad()
def sample_cvae(cvae, device, n: int, denoiser=None):
    per_class = n // XRAY_NUM_CLASSES
    images_out, labels_out = [], []
    for cls in range(XRAY_NUM_CLASSES):
        z = torch.randn(per_class, cvae.latent_dim, device=device)
        y = torch.full((per_class,), cls, dtype=torch.long, device=device)
        samples = cvae.decode(z, y)
        if denoiser is not None:
            samples = denoiser(samples)
        images_out.append(samples.cpu())
        labels_out.append(torch.full((per_class,), cls, dtype=torch.long))
    return torch.cat(images_out, dim=0), torch.cat(labels_out, dim=0)


def train_once(images: torch.Tensor, labels: torch.Tensor, test_ds, device):
    seed_everything()
    model = SmallCNN(XRAY_NUM_CLASSES, XRAY_IMAGE_SIZE).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(images, labels), batch_size=32, shuffle=True)
    for epoch in range(XRAY_CNN_EPOCHS):
        model.train()
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in DataLoader(test_ds, batch_size=64):
            x = x.to(device)
            pred = model(x).argmax(dim=1).cpu()
            all_preds.append(pred); all_labels.append(y)
    pred = torch.cat(all_preds).numpy()
    truth = torch.cat(all_labels).numpy()
    acc = float((pred == truth).mean())
    p, r, f1, _ = precision_recall_fscore_support(truth, pred, average="macro", zero_division=0)
    return acc, float(p), float(r), float(f1)


def main():
    seed_everything()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = load_split("train")
    test_ds = load_split("test")
    real_images = train_ds.tensors[0]
    real_labels = train_ds.tensors[1]

    if XRAY_CNN_REAL_CAP is not None:
        # Keep up to XRAY_CNN_REAL_CAP images PER CLASS so the comparison stays balanced.
        kept_idx = []
        for cls in range(XRAY_NUM_CLASSES):
            cls_idx = (real_labels == cls).nonzero(as_tuple=True)[0].tolist()
            kept_idx.extend(cls_idx[: XRAY_CNN_REAL_CAP])
        kept = torch.tensor(sorted(kept_idx), dtype=torch.long)
        real_images = real_images[kept]
        real_labels = real_labels[kept]
        print(f"Low-data mode: capped real train to {real_images.size(0)} "
              f"({XRAY_CNN_REAL_CAP}/class)")

    print(f"Real train: {real_images.size(0)}; Test: {len(test_ds)}")

    rows = [["run", "train_size", "accuracy", "macro_precision", "macro_recall", "macro_f1"]]

    # Run 1: real only
    acc, p, r, f1 = train_once(real_images, real_labels, test_ds, device)
    rows.append(["real_only", real_images.size(0), acc, p, r, f1])
    print(f"real_only  acc={acc:.4f} P={p:.3f} R={r:.3f} F1={f1:.3f}")

    # Load CVAE for synthetic augmentation (optional)
    if not XRAY_CVAE_CHECKPOINT_PATH.exists():
        print("CVAE checkpoint missing; skipping real+synthetic runs.")
    else:
        blob = torch.load(XRAY_CVAE_CHECKPOINT_PATH, map_location=device)
        cvae = CVAEXRay(
            image_size=blob.get("image_size", XRAY_IMAGE_SIZE),
            latent_dim=blob.get("latent_dim", XRAY_CVAE_LATENT_DIM),
            num_classes=blob.get("num_classes", XRAY_NUM_CLASSES),
            embed_dim=blob.get("embed_dim", XRAY_CVAE_EMBED_DIM),
        ).to(device)
        cvae.load_state_dict(blob["model_state"]); cvae.eval()

        synth_imgs, synth_labels = sample_cvae(cvae, device, XRAY_CNN_SYNTHETIC_AUGMENT_SIZE)
        combined_imgs = torch.cat([real_images, synth_imgs], dim=0)
        combined_labels = torch.cat([real_labels, synth_labels], dim=0)
        acc, p, r, f1 = train_once(combined_imgs, combined_labels, test_ds, device)
        rows.append(["real_plus_cvae", combined_imgs.size(0), acc, p, r, f1])
        print(f"real+cvae  acc={acc:.4f} P={p:.3f} R={r:.3f} F1={f1:.3f}")

        # Run 3: real + denoised CVAE (needs denoiser checkpoint)
        if XRAY_DENOISER_CHECKPOINT_PATH.exists():
            dblob = torch.load(XRAY_DENOISER_CHECKPOINT_PATH, map_location=device)
            denoiser = UNetDenoiser(
                in_channels=1,
                base_channels=dblob.get("base_channels", XRAY_DENOISER_BASE_CHANNELS),
            ).to(device)
            denoiser.load_state_dict(dblob["model_state"]); denoiser.eval()
            synth_imgs_d, synth_labels_d = sample_cvae(cvae, device, XRAY_CNN_SYNTHETIC_AUGMENT_SIZE, denoiser=denoiser)
            combined_imgs = torch.cat([real_images, synth_imgs_d], dim=0)
            combined_labels = torch.cat([real_labels, synth_labels_d], dim=0)
            acc, p, r, f1 = train_once(combined_imgs, combined_labels, test_ds, device)
            rows.append(["real_plus_denoised_cvae", combined_imgs.size(0), acc, p, r, f1])
            print(f"real+denoised_cvae  acc={acc:.4f} P={p:.3f} R={r:.3f} F1={f1:.3f}")
        else:
            print("Denoiser checkpoint missing; skipping real+denoised run.")

    with XRAY_CNN_COMPARISON_PATH.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"Saved comparison to {XRAY_CNN_COMPARISON_PATH}")


if __name__ == "__main__":
    main()
