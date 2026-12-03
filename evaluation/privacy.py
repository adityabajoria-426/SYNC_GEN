"""Exhaustive cosine nearest neighbours and exact standardized-pixel matches."""

import argparse
from pathlib import Path

import numpy as np
from common import grid, json_out, manifest, new_directory, pixels, write_rows
from evaluation.features import Features, cohorts, comparison_protocol
from training.dataset import choose_device


def nearest(queries, reference, block=128):
    def normalize(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    ref = normalize(reference)
    indices, scores = [], []
    for start in range(0, len(queries), block):
        sim = normalize(queries[start : start + block]) @ ref.T
        idx = np.argmax(sim, axis=1)
        indices.extend(idx.tolist())
        scores.extend(sim[np.arange(len(idx)), idx].tolist())
    return np.array(indices), np.array(scores)


def audit(
    real_path,
    synth_path,
    dest,
    encoder="xrv",
    device_name="auto",
    weights=None,
    batch=12,
):
    val, fake = cohorts(real_path, synth_path, "val")
    train = manifest(real_path, "real", "train")
    extractor = Features(encoder, choose_device(device_name), weights)
    reference = extractor(train, batch)
    _, baseline = nearest(extractor(val, batch), reference)
    ids, scores = nearest(extractor(fake, batch), reference)
    threshold = float(np.quantile(baseline, 0.99))
    exact = {r["pixel_sha256"]: i for i, r in enumerate(train)}
    rows = []
    for r, i, score in zip(fake, ids, scores):
        duplicate = exact.get(r["pixel_sha256"])
        rows.append(
            dict(
                synthetic=Path(r["path"]).name,
                requested_label=r["label"],
                nearest_training_image=Path(train[i]["path"]).name,
                neighbor_label=train[i]["label"],
                cosine=float(score),
                above_val_p99=bool(score >= threshold),
                exact_training_image=""
                if duplicate is None
                else Path(train[duplicate]["path"]).name,
            )
        )
    with new_directory(dest) as out:
        write_rows(out / "neighbors.csv", rows)
        json_out(
            out / "summary.json",
            dict(
                comparison=comparison_protocol(synth_path),
                gallery_role=(
                    "comparison cohort only; generator training membership unknown"
                    if comparison_protocol(synth_path).get("provenance")
                    == "external_pretrained"
                    else "generator training cohort"
                ),
                encoder=encoder,
                weights_sha256=extractor.weight_hash,
                reference_train_images=len(train),
                calibration_val_images=len(val),
                queries=len(fake),
                val_nearest_cosine_p99=threshold,
                flagged=int((scores >= threshold).sum()),
                exact_train_matches=sum(bool(r["exact_training_image"]) for r in rows),
                distinct_synthetic_pixels=len({r["pixel_sha256"] for r in fake}),
            ),
        )
        np.save(out / "validation_neighbor_scores.npy", baseline)
        tiles = []
        for i in np.argsort(-scores)[:12]:
            tiles.extend(
                [
                    (pixels(fake[i]), "Synthetic"),
                    (pixels(train[ids[i]]), f"Training {scores[i]:.4f}"),
                ]
            )
        grid(out / "restricted_review.jpg", tiles, columns=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("real")
    p.add_argument("synthetic")
    p.add_argument("output")
    p.add_argument("--encoder", choices=["xrv", "thumbnail"], default="xrv")
    p.add_argument("--device", default="auto")
    p.add_argument("--weights", help="XRV weights cache directory")
    p.add_argument("--batch", type=int, default=12)
    a = p.parse_args()
    audit(a.real, a.synthetic, a.output, a.encoder, a.device, a.weights, a.batch)
