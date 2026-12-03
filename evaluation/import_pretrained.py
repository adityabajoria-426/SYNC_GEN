"""Prepare one sampling preset from the downloadable generator for an external cohort study."""

import argparse
import json
from pathlib import Path

from PIL import Image
from common import digest_file, json_out, manifest, new_directory, sha, write_rows
from data.image import standardize
from inference.checkpoints import MODELS, PRESETS


def prepare(folder, cohort, output, preset, population):
    """Retain the exact model and class without assigning a projection to an image."""
    population = population.strip()
    if not population:
        raise ValueError(
            "Describe the comparison population and how overlap was assessed"
        )
    manifest(cohort, "real")
    size = json.loads((Path(cohort).parent / "audit.json").read_text())["size"]
    if size > 512:
        raise ValueError("Prepare the reference cohort at 512 pixels or less")
    rows, details, seen = [], [], set()
    with new_directory(output) as out:
        for file in sorted(Path(folder).glob("*.png")):
            with Image.open(file) as im:
                if "generation" not in im.info:
                    continue
                m = json.loads(im.info["generation"])
                if m.get("preset") != preset:
                    continue
                label = m["requested_label"]
                if (
                    m.get("source") != "synthetic"
                    or im.mode != "L"
                    or im.size != (512, 512)
                    or label not in MODELS
                    or MODELS[label][:2] != (m.get("model"), m.get("revision"))
                ):
                    raise ValueError(f"Unexpected generator or format in {file.name}")
            key = label, m["seed"]
            if key in seen:
                raise ValueError(
                    f"Repeated class and seed in the selected preset: {key}"
                )
            seen.add(key)
            pixels, _ = standardize(file, size)
            name = f"synthetic_{label}_{m['seed']}.png"
            Image.fromarray(pixels).save(out / name)
            rows.append(
                dict(
                    path=name,
                    source="synthetic",
                    label=label,
                    view="UNKNOWN",
                    seed=m["seed"],
                    pixel_sha256=sha(pixels.tobytes()),
                )
            )
            details.append(dict(original=file.name, sha256=digest_file(file), **m))
        if not rows:
            raise ValueError("No generator PNGs match this preset")
        write_rows(out / "manifest.csv", rows)
        json_out(
            out / "generation.json",
            dict(
                provenance="external_pretrained",
                reference_manifest_sha256=digest_file(cohort),
                training_manifest_sha256=None,
                manifest_sha256=digest_file(out / "manifest.csv"),
                population=population,
                view_comparison="pooled frontal views; generated projection unverified",
                preset=preset,
                sources=details,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images")
    parser.add_argument("real")
    parser.add_argument("output")
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument(
        "--population",
        required=True,
        help="Source and evidence for independence or possible overlap",
    )
    args = parser.parse_args()
    prepare(args.images, args.real, args.output, args.preset, args.population)
