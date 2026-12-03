"""Tiny analytic patterns for software checks only. No clinical images or labels."""

import argparse
import numpy as np
from PIL import Image
from common import new_directory, write_rows


def make(path):
    rng = np.random.default_rng(132)
    with new_directory(path) as root:
        rows = []
        for part, n in [("train", 8), ("val", 8), ("test", 8)]:
            for i in range(n):
                h, w = 42 + i, 58 - i
                yy, xx = np.indices((h, w))
                a = (
                    30
                    + ((xx - 20) ** 2 + (yy - 15) ** 2 < (7 + i % 2 * 5) ** 2) * 85
                    + 20 * np.cos(yy / (2 + i % 2))
                    + rng.normal(0, 10, (h, w))
                )
                name = f"{part}_{i}.png"
                Image.fromarray(np.clip(a, 0, 255).astype("uint8")).save(root / name)
                rows.append(
                    dict(
                        path=name,
                        patient_id=f"{part}-{i}",
                        study_id=f"study-{part}-{i}",
                        label=["NORMAL", "PNEUMONIA"][i % 2],
                        view="AP",
                        split=part,
                        site="fixture",
                    )
                )
        write_rows(root / "input.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    make(p.parse_args().path)
