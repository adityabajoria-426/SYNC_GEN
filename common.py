"""Portable manifests, immutable output directories and shared image I/O."""

import csv
import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

VERSION = "4.1.0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_out(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return [
            {k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)
        ]


@contextmanager
def new_directory(destination):
    """Publish a completed dataset/report only, and refuse existing destinations."""
    target = Path(destination).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".building-") as tmp:
        path = Path(tmp) / "output"
        path.mkdir()
        yield path
        path.rename(target)


def manifest(path, kind, split=None):
    path = Path(path).resolve()
    rows = read_rows(path)
    if not rows or any(r.get("source") != kind for r in rows):
        raise ValueError(f"Expected a {kind} manifest at {path}")
    if kind == "real":
        report = json.loads((path.parent / "audit.json").read_text())
        if report["manifest_sha256"] != digest_file(path):
            raise ValueError("Prepared manifest changed. Prepare a new cohort.")
    rows = [r for r in rows if split is None or r["split"] == split]
    if not rows:
        raise ValueError(f"Empty partition {split}")
    return [dict(r, path=str((path.parent / r["path"]).resolve())) for r in rows]


def pixels(row):
    with Image.open(row["path"]) as image:
        array = np.asarray(image)
    if array.ndim != 2 or array.dtype != np.uint16:
        raise ValueError(f"Expected standardized 16-bit grayscale PNG: {row['path']}")
    if sha(array.tobytes()) != row["pixel_sha256"]:
        raise ValueError(f"Prepared pixels changed: {row['path']}")
    return array


def grid(path, tiles, columns=4, thumb=144):
    """Tiles are (uint16 array, short caption) pairs. Private review output."""
    canvas = Image.new(
        "RGB",
        (columns * thumb, ((len(tiles) + columns - 1) // columns) * (thumb + 26)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for i, (array, title) in enumerate(tiles):
        x, y = (i % columns) * thumb, (i // columns) * (thumb + 26)
        image = Image.fromarray((array >> 8).astype("uint8"))
        canvas.paste(ImageOps.contain(image, (thumb, thumb)), (x, y))
        draw.text((x + 2, y + thumb + 3), title, fill="black")
    canvas.save(path)
