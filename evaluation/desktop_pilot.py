"""Descriptive evaluation of the unconditional model on its published 256 px source split.

Pass the exact public train.zip and test.zip. No patient identity is inferred.
Outputs aggregate metrics, flagged archive-member references and pixel hashes.
"""

import argparse
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from common import digest_file, json_out, new_directory, sha
from evaluation.features import Features
from evaluation.privacy import nearest
from evaluation.statistics import metrics
from inference.desktop import DesktopGenerator, MODEL, REVISION

SPLITS = {
    "train": "4f6bebedf8da5eccec32704784fb0090d3d6bc27dbf11d5d2f57c3acacd45dd8",
    "test": "8c2adfe0fe76517412eccd6cab31fd6bd5603c9307458b14f4fe77203bed76d8",
}


def gallery(path, split):
    if digest_file(path) != SPLITS[split]:
        raise ValueError(
            f"Expected the published {split} archive revision recorded in this script"
        )
    thumbs, hashes, names, labels = [], [], [], []
    with ZipFile(path) as archive:
        for name, label in json.loads(archive.read("dataset.json"))["labels"]:
            with Image.open(io.BytesIO(archive.read(name))) as im:
                if im.size != (256, 256) or im.mode != "L":
                    raise ValueError(
                        "The archive must contain the intended grayscale cohort"
                    )
                hashes.append(sha(np.asarray(im).tobytes()))
                thumbs.append(thumbnail(im))
            names.append(name)
            labels.append(label)
    return np.stack(thumbs), hashes, names, labels


def thumbnail(image):
    return np.asarray(
        image.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32
    ).reshape(-1)


def feature_row(image, path):
    a = np.asarray(image, dtype=np.uint16) * 257
    Image.fromarray(a).save(path)
    return {"path": str(path), "pixel_sha256": sha(a.tobytes())}


def run(train_zip, test_zip, dest, count=64, seed=601):
    if count < 2 or seed < 0:
        raise ValueError("Use a nonnegative seed and at least two images per group")
    train_thumbs, train_hashes, train_names, _ = gallery(train_zip, "train")
    test_thumbs, test_hashes, test_names, test_labels = gallery(test_zip, "test")
    train_set = set(train_hashes)
    seen = set(train_set)
    eligible = []
    for index, key in enumerate(test_hashes):
        if key not in seen:
            seen.add(key)
            eligible.append(index)
    if 2 * count > len(eligible):
        raise ValueError("Too few distinct reference images")
    chosen = np.random.default_rng(seed).permutation(eligible)[: 2 * count]
    model = DesktopGenerator(threads=2)
    with (
        new_directory(dest) as out,
        tempfile.TemporaryDirectory() as tmp,
        ZipFile(test_zip) as test,
    ):
        tmp = Path(tmp)
        real = []
        for i in chosen:
            with Image.open(io.BytesIO(test.read(test_names[i]))) as im:
                real.append(feature_row(im, tmp / f"real_{i}.png"))
        fake, hashes, thumbs = [], [], []
        for i in range(count):
            im, _ = model.generate(seed + i)
            hashes.append(sha(np.asarray(im).tobytes()))
            thumbs.append(thumbnail(im))
            fake.append(feature_row(im, tmp / f"syn_{i}.png"))
        neighbors, scores = nearest(np.stack(thumbs), train_thumbs)
        _, real_scores = nearest(test_thumbs[eligible], train_thumbs)
        th = float(np.quantile(real_scores, 0.99))
        report = dict(
            model_revision=REVISION,
            model_onnx_sha256=digest_file(MODEL),
            data_repository="Purino/chest-xray-pneumonia-256-fullframe-gray",
            data_revision="558d8fad0b36f170a8f706370cc8dba5a7161e3d",
            archive_sha256=SPLITS,
            design="Published image-level test split, two random disjoint groups. Patient disjointness unverified. Unconditional generation; class and view mixtures uncontrolled.",
            seeds=[seed, seed + count - 1],
            n_per_arm=count,
            real_a_normal=sum(test_labels[i] == 0 for i in chosen[:count]),
            real_b_normal=sum(test_labels[i] == 0 for i in chosen[count:]),
            real_train=len(train_hashes),
            available_test=len(test_hashes),
            distinct_eligible_test=len(eligible),
            exact_test_to_train=sum(h in train_set for h in test_hashes),
            duplicates_inside_synthetic=len(hashes) - len(set(hashes)),
            exact_synthetic_to_train=sum(h in train_set for h in hashes),
            thumbnail_nn=dict(
                real_test_to_train_p99=th,
                synthetic_to_train_median=float(np.median(scores)),
                synthetic_at_or_above_real_p99=int((scores >= th).sum()),
            ),
            features={},
        )
        for key in ("inception", "xrv"):
            model_features = Features(key, torch.device("cpu"))
            a = model_features(real[:count], 4)
            b = model_features(real[count:], 4)
            s = model_features(fake, 4)
            report["features"][key] = dict(
                weights_sha256=model_features.weight_hash,
                real_vs_real=metrics(a, b, seed),
                real_vs_synthetic=metrics(a, s, seed),
            )
            del model_features
        report["flagged_pairs"] = [
            {
                "seed": seed + int(i),
                "train_archive_member": train_names[neighbors[i]],
                "cosine": float(scores[i]),
            }
            for i in np.flatnonzero(scores >= th)
        ]
        json_out(out / "metrics.json", report)
        json_out(
            out / "selection.json",
            dict(real=[test_hashes[i] for i in chosen], synthetic=hashes),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train_zip")
    p.add_argument("test_zip")
    p.add_argument("output")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=601)
    args = p.parse_args()
    run(args.train_zip, args.test_zip, args.output, args.count, args.seed)
