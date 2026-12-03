"""Generate one (or several) CVAE images for a single class.

Usage examples:
    python scripts/generate_one.py horse
    python scripts/generate_one.py airplane --count 4
    python scripts/generate_one.py                    # interactive prompt

Available classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    CIFAR_CLASS_NAMES,
    CVAE_CHECKPOINT_PATH,
    CVAE_EMBED_DIM,
    CVAE_LATENT_DIM,
    CVAE_NUM_CLASSES,
    FIGURES_DIR,
)
from models import CVAE


def load_model(device):
    if not CVAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "Run python scripts/train_cvae.py first to produce checkpoints/cvae.pt"
        )
    checkpoint = torch.load(CVAE_CHECKPOINT_PATH, map_location=device)
    model = CVAE(
        latent_dim=checkpoint.get("latent_dim", CVAE_LATENT_DIM),
        num_classes=checkpoint.get("num_classes", CVAE_NUM_CLASSES),
        embed_dim=checkpoint.get("embed_dim", CVAE_EMBED_DIM),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def resolve_class(user_input):
    text = user_input.strip().lower()
    if text.isdigit():
        idx = int(text)
        if 0 <= idx < len(CIFAR_CLASS_NAMES):
            return idx, CIFAR_CLASS_NAMES[idx]
    if text in CIFAR_CLASS_NAMES:
        return CIFAR_CLASS_NAMES.index(text), text
    matches = [name for name in CIFAR_CLASS_NAMES if name.startswith(text)]
    if len(matches) == 1:
        name = matches[0]
        return CIFAR_CLASS_NAMES.index(name), name
    raise ValueError(
        f"Unknown class {user_input!r}. Choose one of: {', '.join(CIFAR_CLASS_NAMES)}"
    )


def main():
    parser = argparse.ArgumentParser(description="Generate one CVAE image per class.")
    parser.add_argument("class_name", nargs="?", help="e.g. horse, airplane, cat, or 0-9")
    parser.add_argument("--count", type=int, default=1, help="How many images to generate (default 1)")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducibility")
    args = parser.parse_args()

    if args.class_name is None:
        print("Available classes: " + ", ".join(CIFAR_CLASS_NAMES))
        args.class_name = input("Which class? ")

    class_idx, class_name = resolve_class(args.class_name)

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    with torch.no_grad():
        z = torch.randn(args.count, model.latent_dim, device=device)
        labels = torch.full((args.count,), class_idx, dtype=torch.long, device=device)
        images = model.decode(z, labels).cpu().clamp(0, 1)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    grid = make_grid(images, nrow=min(args.count, 4), padding=2)
    output_path = FIGURES_DIR / f"cvae_{class_name}.png"

    figure, axis = plt.subplots(figsize=(max(2, args.count * 1.5), 3))
    axis.imshow(grid.permute(1, 2, 0).numpy())
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(f"{class_name} ({args.count} sample{'s' if args.count > 1 else ''})", fontsize=12)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved {args.count} {class_name} image(s) to {output_path}")


if __name__ == "__main__":
    main()
