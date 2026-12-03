"""Prepare an immutable, patient-grouped display-space cohort from a CSV inventory."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from common import (
    digest_file,
    grid,
    json_out,
    new_directory,
    read_rows,
    sha,
    write_rows,
)
from data.image import standardize

PARTS = ("train", "val", "test")


def assign_splits(rows, seed):
    """Honor declared partitions. Empty partitions are assigned as whole patients."""
    owner, study_owner = {}, {}
    for row in rows:
        patient, study, part = row["patient_id"], row["study_id"], row["split"]
        if not patient or patient.lower() in {"unknown", "na", "n/a", "none", "nan"}:
            raise ValueError(
                "Verified, pseudonymous patient_id is required for every image"
            )
        if study and study_owner.setdefault(study, patient) != patient:
            raise ValueError("A study is linked to multiple patients")
        if part and (part not in PARTS or owner.setdefault(patient, part) != part):
            raise ValueError(
                "Invalid provided split or patient crosses official partitions"
            )
    for r in rows:
        r["split"] = owner.get(r["patient_id"], "")
    free = [r for r in rows if not r["split"]]
    fixed = {r["split"] for r in rows if r["split"]}
    if free:
        # Disallow implicit mixing of a provided official scheme with random reassignment,
        # except an explicitly locked test with a development pool.
        if fixed not in (set(), {"test"}):
            raise ValueError(
                "Supply all partitions, all blank, or locked test plus blank development pool"
            )
        groups = np.array([r["patient_id"] for r in free])
        labels = np.array([r["label"] for r in free])

        def choose(indices, fraction, split_seed):
            if len(set(groups[indices])) < 2:
                raise ValueError(
                    "Too few independent patients for requested partitions"
                )
            target = Counter(labels[indices])
            best = None
            splitter = GroupShuffleSplit(
                n_splits=128, test_size=fraction, random_state=split_seed
            )
            for a, b in splitter.split(indices, groups=groups[indices]):
                left, right = indices[a], indices[b]
                counts = Counter(labels[right])
                if set(counts) != set(target) or set(labels[left]) != set(target):
                    continue
                score = sum(abs(counts[k] / target[k] - fraction) for k in target)
                if best is None or score < best[0]:
                    best = (score, left, right)
            if best is None:
                raise ValueError(
                    "Unable to create partitions containing all labels. Inspect patient counts."
                )
            return best[1:]

        dev = np.arange(len(free))
        if not fixed:
            dev, test = choose(dev, 0.15, seed)
            for i in test:
                free[i]["split"] = "test"
        train, val = choose(dev, 0.15 / 0.85, seed + 1)
        for part, indices in [("train", train), ("val", val)]:
            for i in indices:
                free[i]["split"] = part
    labels = {r["label"] for r in rows}
    for part in PARTS:
        if {r["label"] for r in rows if r["split"] == part} != labels:
            raise ValueError(
                f"{part} is missing a class. Inspect patient counts and preassigned splits."
            )


def difference_hash(image):
    x = np.asarray(
        Image.fromarray((image >> 8).astype("uint8")).resize(
            (9, 8), Image.Resampling.LANCZOS
        )
    )
    return int.from_bytes(np.packbits(x[:, 1:] > x[:, :-1]).tobytes(), "little")


def prepare(csv_path, root, output, size, seed):
    if size < 16 or size % 8:
        raise ValueError("Size must be at least 16 and divisible by 8")
    rows = read_rows(csv_path)
    if not rows or not {"path", "label", "patient_id"} <= rows[0].keys():
        raise ValueError("CSV needs path, label and patient_id")
    for r in rows:
        r["view"] = (r.get("view") or "UNKNOWN").upper()
        r["split"] = r.get("split", "").lower()
        r["study_id"] = r.get("study_id", "")
        r["label"] = r["label"].upper()
        if r["label"] not in {"NORMAL", "PNEUMONIA"} or r["view"] not in {
            "AP",
            "PA",
            "UNKNOWN",
        }:
            raise ValueError(
                "Expected binary chest label and AP/PA/UNKNOWN frontal view"
            )
    assign_splits(rows, seed)
    with new_directory(output) as out:
        (out / "images").mkdir()
        prepared, qc, near, bands, seen = [], [], [], defaultdict(list), {}
        near_count = 0
        strata_tiles = defaultdict(list)
        for i, r in enumerate(rows):
            file = Path(root) / r["path"]
            image, meta = standardize(file, size)
            dv = meta.get("dicom_view", "")
            if dv:
                if dv not in {"AP", "PA"} or r["view"] not in {dv, "UNKNOWN"}:
                    raise ValueError(f"Check frontal view in source row {i + 2}")
                r["view"] = dv
            key = sha(image.tobytes())
            if key in seen:
                raise ValueError(
                    f"Identical model inputs at CSV rows {seen[key]} and {i + 2}. Resolve duplicate before training."
                )
            seen[key] = i + 2
            name = f"images/{i:07d}.png"
            Image.fromarray(image).save(out / name)
            dh = difference_hash(image)
            candidates = set()
            for j in range(4):
                band = (j, (dh >> (16 * j)) & 65535)
                candidates.update(bands[band])
                bands[band].append((i, r["split"], dh))
            for other, split, oh in sorted(candidates):
                distance = (dh ^ oh).bit_count()
                if split != r["split"] and distance <= 3:
                    near_count += 1
                    if len(near) < 1000:
                        near.append([other + 2, i + 2, distance])
            record = dict(
                path=name,
                source="real",
                split=r["split"],
                patient_id=r["patient_id"],
                study_id=r["study_id"],
                label=r["label"],
                view=r["view"],
                site=r.get("site", ""),
                pixel_sha256=key,
            )
            prepared.append(record)
            qc.append(
                dict(
                    csv_row=i + 2,
                    split=r["split"],
                    label=r["label"],
                    view=r["view"],
                    site=r.get("site", ""),
                    **{
                        k: meta.get(k, "")
                        for k in [
                            "width",
                            "height",
                            "content_width",
                            "content_height",
                            "edge_white_fraction",
                            "pad_fraction",
                            "p_low",
                            "p_high",
                            "burned_in",
                            "has_overlay",
                        ]
                    },
                )
            )
            bucket = strata_tiles[(r["split"], r["label"], r["view"])]
            if len(bucket) < 3:
                bucket.append((image, f"{i + 2} {r['label']} {r['view']}"))
        write_rows(out / "manifest.csv", prepared)
        write_rows(out / "qc.csv", qc)
        for part in PARTS:
            tiles = [
                item for k, b in strata_tiles.items() if k[0] == part for item in b
            ]
            grid(out / f"qc_{part}.jpg", tiles)
        counts = {}
        for part in PARTS:
            group = [r for r in prepared if r["split"] == part]
            counts[part] = dict(
                images=len(group),
                patients=len({r["patient_id"] for r in group}),
                label=dict(Counter(r["label"] for r in group)),
                label_view_site=dict(
                    Counter("|".join([r["label"], r["view"], r["site"]]) for r in group)
                ),
            )
        warnings = []
        for part, c in counts.items():
            if min(c["label"].values()) < 50:
                warnings.append(
                    f"{part}: fewer than 50 images for a class; classwise estimates will be unstable."
                )
            if max(c["label"].values()) / min(c["label"].values()) > 2:
                warnings.append(f"{part}: class image-count ratio exceeds 2.")
        if near_count:
            warnings.append(
                "Review cross-partition perceptual hash candidates before interpreting performance."
            )
        if any(r["burned_in"] == "YES" or r["has_overlay"] is True for r in qc):
            warnings.append(
                "Review flagged DICOM annotations/overlays and remove identifying pixels upstream."
            )
        json_out(
            out / "audit.json",
            dict(
                size=size,
                seed=seed,
                counts=counts,
                warnings=warnings,
                source_inventory_sha256=digest_file(csv_path),
                manifest_sha256=digest_file(out / "manifest.csv"),
                near_pair_count=near_count,
                first_1000_near_pairs_csv_rows_and_hamming_distance=near,
            ),
        )
        print(counts, warnings)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory")
    p.add_argument("root")
    p.add_argument("output")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    prepare(a.inventory, a.root, a.output, a.size, a.seed)
