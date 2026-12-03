"""Retrain an original V3 model on the same prepared cohort as the flow model."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from common import digest_file, manifest, new_directory, pixels

LABELS = ("NORMAL", "PNEUMONIA")
CHECKPOINTS = {
    "cvae": "cvae_xray.pt",
    "denoiser": "denoiser_xray.pt",
    "cgan": "cgan_xray.pt",
}


def fit(kind, cohort, output, epochs=None, batch=None, cpu=False):
    if kind not in CHECKPOINTS or any(x is not None and x < 1 for x in (epochs, batch)):
        raise ValueError("Provide a supported model and positive training settings")
    cohort = Path(cohort).resolve()
    if json.loads((cohort.parent / "audit.json").read_text())["size"] != 128:
        raise ValueError("Prepare the comparison cohort with --size 128")
    train = manifest(cohort, "real", "train")
    val = manifest(cohort, "real", "val")
    views = {row["view"] for row in train + val}
    if len(views) != 1:
        raise ValueError(
            "The original generator only conditions on class. Prepare one frontal view per baseline cohort."
        )
    batch_size = batch or (16 if kind == "denoiser" else 32)
    if kind == "cgan" and (batch_size < 2 or len(train) < batch_size):
        raise ValueError(
            "DCGAN requires at least one full batch of two or more train images"
        )
    with (
        new_directory(output) as out,
        tempfile.TemporaryDirectory(dir=out.parent) as tmp,
    ):
        # The historical loader expects tensors in [0,1]. Only train and validation are exported.
        for split, rows in (("train", train), ("val", val)):
            images = torch.empty(len(rows), 1, 128, 128)
            for index, row in enumerate(rows):
                a = pixels(row)
                if a.shape != (128, 128):
                    raise ValueError("Baseline needs native prepared 128x128 inputs")
                images[index, 0] = torch.from_numpy(a.astype(np.float32) / 65535.0)
            labels = torch.tensor([LABELS.index(row["label"]) for row in rows])
            torch.save({"images": images, "labels": labels}, Path(tmp) / f"{split}.pt")
            del images
        command = [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("_baseline_worker.py")),
            kind,
            str(out),
            str(tmp),
            str(epochs or 0),
            str(batch_size),
        ]
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(command, check=True, env=env)
        file = out / "checkpoints" / CHECKPOINTS[kind]
        saved = torch.load(file, map_location="cpu", weights_only=True)
        saved["xrgen_training"] = dict(
            manifest_sha256=digest_file(cohort),
            view=next(iter(views)),
            train_images=len(train),
            val_images=len(val),
            kind=kind,
            labels=list(LABELS),
            batch=batch_size,
        )
        torch.save(saved, file)
        print("Saved", Path(output) / "checkpoints" / file.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=CHECKPOINTS)
    p.add_argument("cohort")
    p.add_argument("output")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    fit(a.kind, a.cohort, a.output, a.epochs, a.batch, a.cpu)
