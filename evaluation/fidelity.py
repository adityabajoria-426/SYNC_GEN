"""Patient-disjoint real/real calibration and class/view-matched synthetic comparison."""

import argparse
from collections import defaultdict

import numpy as np
from common import grid, json_out, new_directory, pixels
from evaluation.features import Features, cohorts, comparison_protocol
from evaluation.statistics import metrics
from training.dataset import choose_device


def matched_groups(real, fake, seed):
    rng = np.random.default_rng(seed)
    patients = np.array(sorted({r["patient_id"] for r in real}))
    if len(patients) < 4:
        raise ValueError(
            "At least four held-out patients needed for two independent references"
        )

    def strata(rows):
        buckets = defaultdict(list)
        for row in rows:
            buckets[(row["label"], row["view"])].append(row)
        return buckets

    f = strata(fake)
    keys = sorted(strata(real))
    best = None
    # Use only label, view and group counts to avoid encoding similarity in reference selection.
    for _ in range(50):
        rng.shuffle(patients)
        group = set(patients[: len(patients) // 2])
        a = strata([r for r in real if r["patient_id"] in group])
        b = strata([r for r in real if r["patient_id"] not in group])
        ns = [min(len(a[k]), len(b[k]), len(f[k])) for k in keys]
        if min(ns) > 0 and (best is None or sum(ns) > best[0]):
            best = sum(ns), a, b, ns
    if best is None:
        raise ValueError(
            "Cannot cover every held-out class/view in both patient subsets and synthetic data"
        )
    _, a, b, ns = best
    matched = [[], [], []]
    for k, n in zip(keys, ns):
        for out, bucket in zip(matched, [a[k], b[k], f[k]]):
            out.extend(bucket[i] for i in rng.choice(len(bucket), n, replace=False))
    return matched, dict(zip(["|".join(k) for k in keys], ns))


def evaluate(
    real_path,
    synth_path,
    dest,
    encoder="inception",
    split="val",
    seed=42,
    device_name="auto",
    weights=None,
    batch=12,
):
    real, fake = cohorts(real_path, synth_path, split)
    groups, counts = matched_groups(real, fake, seed)
    extractor = Features(encoder, choose_device(device_name), weights)
    a, b, s = [extractor(rows, batch) for rows in groups]

    def compare(x, y):
        values = metrics(x, y, seed)
        if encoder == "inception":
            values["FID"] = values.pop("frechet")
            values["KID_raw"] = values.pop("polynomial_mmd_unbiased")
        return values

    report = dict(
        comparison=comparison_protocol(synth_path),
        encoder=encoder,
        weights_sha256=extractor.weight_hash,
        seed=seed,
        reference_split=split,
        counts_per_arm=counts,
        available_real=len(real),
        available_synthetic=len(fake),
        n_per_arm=len(a),
        dimensions=a.shape[1],
        real_vs_real=compare(a, b),
        real_vs_synthetic=compare(a, s),
        per_label={},
    )
    for label in sorted({r["label"] for r in real}):
        mask = np.array([r["label"] == label for r in groups[0]])
        report["per_label"][label] = (
            dict(
                n=int(mask.sum()),
                real_vs_real=compare(a[mask], b[mask]),
                real_vs_synthetic=compare(a[mask], s[mask]),
            )
            if mask.sum() >= 2
            else dict(n=int(mask.sum()))
        )
    with new_directory(dest) as out:
        json_out(out / "metrics.json", report)
        # PCA fitted on reference images only. Coordinates stay local to this experiment.
        from sklearn.decomposition import PCA
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fit = PCA(n_components=2, svd_solver="full").fit(np.vstack([a, b]))
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for feat, name in zip((a, b, s), ("Real A", "Real B", "Synthetic")):
            xy = fit.transform(feat)
            ax.scatter(*xy.T, s=15, alpha=0.55, label=name)
        ax.set(
            xlabel="Real-reference PC 1",
            ylabel="Real-reference PC 2",
            title=f"{encoder} features on {split}",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "features.png", dpi=125)
        plt.close(fig)
        rng = np.random.default_rng(seed)
        tiles = []
        for i in rng.choice(len(a), min(12, len(a)), replace=False):
            for rows, tag in zip(groups, ("Real A", "Real B", "Synthetic")):
                tiles.append((pixels(rows[i]), f"{tag} {rows[i]['label']}"))
        grid(out / "review.jpg", tiles, columns=3)
        json_out(
            out / "selection.json",
            {
                name: [r["pixel_sha256"] for r in rows]
                for rows, name in zip(groups, ("real_a", "real_b", "synthetic"))
            },
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("real")
    p.add_argument("synthetic")
    p.add_argument("output")
    p.add_argument("--encoder", choices=["inception", "xrv"], default="inception")
    p.add_argument(
        "--weights", help="Local Inception weights file or XRV cache directory"
    )
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    evaluate(
        a.real,
        a.synthetic,
        a.output,
        a.encoder,
        a.split,
        a.seed,
        a.device,
        a.weights,
        a.batch,
    )
