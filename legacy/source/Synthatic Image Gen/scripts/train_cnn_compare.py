import csv
import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn, optim
from torch.utils.data import ConcatDataset, DataLoader, Dataset

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    BATCH_SIZE,
    CNN_COMPARISON_PATH,
    CNN_EPOCHS,
    LATENT_DIM,
    METRICS_PATH,
    NUM_WORKERS,
    SPLITS_DIR,
    SYNTHETIC_AUGMENT_SIZE,
    TEST_EVAL_SIZE,
    VAE_CHECKPOINT_PATH,
)
from models import VAE
from scripts.common import load_cifar10, make_subset, seed_everything


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_classifier(name, train_dataset, test_dataset, device):
    seed_everything()
    model = SmallCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    for epoch in range(1, CNN_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        avg_loss = total_loss / len(train_loader.dataset)
        print(f"{name} epoch {epoch}/{CNN_EPOCHS} loss={avg_loss:.4f}")

    return evaluate_classifier(model, test_loader, device)


def evaluate_classifier(model, loader, device):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            predictions.extend(torch.argmax(logits, dim=1).cpu().tolist())
            targets.extend(y.tolist())

    correct = sum(int(pred == target) for pred, target in zip(predictions, targets))
    accuracy = correct / len(targets)
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets,
        predictions,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }


class ReconstructedDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = [int(v) for v in labels.tolist()]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def build_reconstruction_dataset(vae, source_dataset, device):
    loader = DataLoader(
        source_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    images = []
    labels = []
    seen = 0

    vae.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            reconstruction, _, _ = vae(x)
            images.append(reconstruction.cpu().clamp(0, 1))
            labels.append(y.cpu())
            seen += x.size(0)
            if seen >= SYNTHETIC_AUGMENT_SIZE:
                break

    image_tensor = torch.cat(images, dim=0)[:SYNTHETIC_AUGMENT_SIZE]
    label_tensor = torch.cat(labels, dim=0)[:SYNTHETIC_AUGMENT_SIZE]
    return ReconstructedDataset(image_tensor, label_tensor)


def load_trained_vae(device):
    if not VAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError("Run python scripts/train_vae.py before CNN comparison.")

    checkpoint = torch.load(VAE_CHECKPOINT_PATH, map_location=device)
    model = VAE(latent_dim=checkpoint.get("latent_dim", LATENT_DIM)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model


def main():
    seed_everything()
    CNN_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)

    split_path = SPLITS_DIR / "cifar10_v1_splits.json"
    if not split_path.exists():
        raise FileNotFoundError("Run python scripts/prepare_data.py before CNN comparison.")

    splits = json.loads(split_path.read_text(encoding="utf-8"))
    train_dataset = make_subset(load_cifar10(train=True), splits["train"])
    test_indices = splits["test"][:TEST_EVAL_SIZE]
    test_dataset = make_subset(load_cifar10(train=False), test_indices)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = load_trained_vae(device)
    synthetic_dataset = build_reconstruction_dataset(vae, train_dataset, device)
    augmented_dataset = ConcatDataset([train_dataset, synthetic_dataset])

    print(f"Training real-only CNN on {len(train_dataset)} images.")
    real_only = train_classifier("real-only", train_dataset, test_dataset, device)

    print(f"Training augmented CNN on {len(augmented_dataset)} images.")
    real_plus_synthetic = train_classifier("real-plus-synthetic", augmented_dataset, test_dataset, device)

    rows = [
        ["run", "train_size", "accuracy", "macro_precision", "macro_recall", "macro_f1"],
        [
            "real_only",
            len(train_dataset),
            real_only["accuracy"],
            real_only["macro_precision"],
            real_only["macro_recall"],
            real_only["macro_f1"],
        ],
        [
            "real_plus_vae_reconstructions",
            len(augmented_dataset),
            real_plus_synthetic["accuracy"],
            real_plus_synthetic["macro_precision"],
            real_plus_synthetic["macro_recall"],
            real_plus_synthetic["macro_f1"],
        ],
    ]

    with CNN_COMPARISON_PATH.open("w", newline="", encoding="utf-8") as output_file:
        csv.writer(output_file).writerows(rows)

    with METRICS_PATH.open("a", newline="", encoding="utf-8") as metrics_file:
        writer = csv.writer(metrics_file)
        writer.writerow(["cnn_real_only_accuracy", real_only["accuracy"]])
        writer.writerow(["cnn_real_plus_vae_reconstruction_accuracy", real_plus_synthetic["accuracy"]])

    print(f"Saved CNN comparison to {CNN_COMPARISON_PATH}")


if __name__ == "__main__":
    main()
