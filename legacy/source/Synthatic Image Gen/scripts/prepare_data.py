import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import SEED, SPLITS_DIR, SUBSET_SIZE, TRAIN_RATIO, VAL_RATIO
from scripts.common import load_cifar10, seed_everything


def main():
    seed_everything()
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = load_cifar10(train=True)
    test_dataset = load_cifar10(train=False)

    rng = np.random.default_rng(SEED)
    subset_indices = rng.choice(len(train_dataset), size=SUBSET_SIZE, replace=False)
    rng.shuffle(subset_indices)

    train_end = int(SUBSET_SIZE * TRAIN_RATIO)
    val_end = train_end + int(SUBSET_SIZE * VAL_RATIO)

    split_payload = {
        "seed": SEED,
        "subset_size": SUBSET_SIZE,
        "train": subset_indices[:train_end].tolist(),
        "val": subset_indices[train_end:val_end].tolist(),
        "test": list(range(len(test_dataset))),
    }

    split_path = SPLITS_DIR / "cifar10_v1_splits.json"
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")
    print(f"Saved reproducible split file to {split_path}")
    print(f"Train: {len(split_payload['train'])}, Val: {len(split_payload['val'])}, Test: {len(split_payload['test'])}")


if __name__ == "__main__":
    main()
