"""Prepare the chest X-ray pneumonia dataset.

Reads images from `XRAY_RAW_DIR/{train,val,test}/{NORMAL,PNEUMONIA}` (the
layout Kaggle ships; see README_XRAY.md for the download step), converts them
to 1-channel 128x128 float tensors in [0, 1], caps each class at
`XRAY_PER_CLASS_CAP` for balance, and writes a seeded 70/15/15 split to
`XRAY_SPLITS_DIR/{train,val,test}.pt`.

Each .pt file holds a dict: {"images": FloatTensor[N,1,H,W], "labels": LongTensor[N]}.
Label 0 = NORMAL, label 1 = PNEUMONIA.
"""

import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    XRAY_CLASS_NAMES,
    XRAY_IMAGE_SIZE,
    XRAY_PER_CLASS_CAP,
    XRAY_RAW_DIR,
    XRAY_SPLITS_DIR,
    XRAY_TEST_RATIO,
    XRAY_TRAIN_RATIO,
    XRAY_VAL_RATIO,
)
from scripts.common import seed_everything


IMAGE_EXTS = {".jpeg", ".jpg", ".png"}


def _collect_class_paths(class_name: str) -> list[Path]:
    """Walk every Kaggle split folder and gather all images for one class."""
    paths: list[Path] = []
    if not XRAY_RAW_DIR.exists():
        raise FileNotFoundError(
            f"Expected the Kaggle chest-xray dataset at {XRAY_RAW_DIR}. "
            "See README_XRAY.md for the download step."
        )
    for split in ("train", "val", "test"):
        class_dir = XRAY_RAW_DIR / split / class_name
        if not class_dir.exists():
            continue
        for path in class_dir.iterdir():
            if path.suffix.lower() in IMAGE_EXTS:
                paths.append(path)
    paths.sort()
    return paths


def _load_tensor(path: Path, transform) -> torch.Tensor:
    with Image.open(path) as img:
        img = img.convert("L")  # grayscale, single channel
        return transform(img)


def main():
    seed_everything()
    XRAY_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.Resize((XRAY_IMAGE_SIZE, XRAY_IMAGE_SIZE)),
            transforms.ToTensor(),  # produces FloatTensor[1,H,W] in [0, 1]
        ]
    )

    all_images: list[torch.Tensor] = []
    all_labels: list[int] = []

    for label, class_name in enumerate(XRAY_CLASS_NAMES):
        paths = _collect_class_paths(class_name)
        print(f"{class_name}: found {len(paths)} source images")
        # Reproducible per-class shuffle, then cap.
        order = torch.randperm(len(paths)).tolist()
        kept = order[: XRAY_PER_CLASS_CAP]
        for idx in kept:
            all_images.append(_load_tensor(paths[idx], transform))
            all_labels.append(label)
        print(f"{class_name}: kept {len(kept)} after per-class cap")

    images = torch.stack(all_images)
    labels = torch.tensor(all_labels, dtype=torch.long)

    # Shuffle the combined pool, then split.
    perm = torch.randperm(images.size(0))
    images = images[perm]
    labels = labels[perm]
    total = images.size(0)
    train_end = int(round(total * XRAY_TRAIN_RATIO))
    val_end = train_end + int(round(total * XRAY_VAL_RATIO))

    splits = {
        "train": (images[:train_end], labels[:train_end]),
        "val": (images[train_end:val_end], labels[train_end:val_end]),
        "test": (images[val_end:], labels[val_end:]),
    }

    for name, (split_images, split_labels) in splits.items():
        out_path = XRAY_SPLITS_DIR / f"{name}.pt"
        torch.save({"images": split_images, "labels": split_labels}, out_path)
        print(f"{name}: {split_images.size(0)} images -> {out_path}")

    print(
        f"Done. Total {total} images, image size {XRAY_IMAGE_SIZE}x{XRAY_IMAGE_SIZE}, "
        f"ratio {XRAY_TRAIN_RATIO}/{XRAY_VAL_RATIO}/{XRAY_TEST_RATIO}."
    )


if __name__ == "__main__":
    main()
