"""Isolate the old trainers' absolute imports and redirect all writes into a new run."""

import importlib
from pathlib import Path
import sys


def main():
    kind, dest, splits, epochs, batch = sys.argv[1:]
    root = (
        Path(__file__).resolve().parents[1]
        / "legacy"
        / "source"
        / "Synthatic Image Gen"
    )
    sys.path.insert(0, str(root))
    config = importlib.import_module("config")
    for key, value in list(vars(config).items()):
        if isinstance(value, Path) and value.is_relative_to(root):
            setattr(config, key, Path(dest) / value.relative_to(root))
    config.XRAY_SPLITS_DIR = Path(splits)
    prefix = {"cvae": "XRAY_CVAE", "cgan": "XRAY_CGAN", "denoiser": "XRAY_DENOISER"}[
        kind
    ]
    if int(epochs):
        setattr(config, prefix + "_EPOCHS", int(epochs))
    setattr(config, prefix + "_BATCH_SIZE", int(batch))
    name = {
        "cvae": "train_cvae_xray",
        "cgan": "train_cgan_xray",
        "denoiser": "train_denoiser",
    }[kind]
    importlib.import_module("scripts." + name).main()


if __name__ == "__main__":
    main()
