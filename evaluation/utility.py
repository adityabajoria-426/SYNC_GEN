"""Fixed-budget binary classification with paired patient-cluster uncertainty intervals."""

import argparse

import numpy as np
import torch
from torch import nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from common import json_out, new_directory, pixels, write_rows
from evaluation.features import cohorts, comparison_protocol
from training.dataset import choose_device

ARMS = ("real_only", "real_plus_synthetic", "synthetic_only")


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        incoming = 1
        for width in (24, 48, 96, 128):
            layers.extend(
                [
                    nn.Conv2d(incoming, width, 3, stride=2, padding=1),
                    nn.GroupNorm(8, width),
                    nn.SiLU(),
                ]
            )
            incoming = width
        self.net = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def tensors(rows, device):
    x = np.stack([pixels(r).astype(np.float32) / 32767.5 - 1 for r in rows])
    y = [int(r["label"] == "PNEUMONIA") for r in rows]
    return torch.from_numpy(x[:, None]).to(device), torch.tensor(
        y, dtype=torch.float32, device=device
    )


def scores(y, p):
    prediction = p >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return dict(
        auroc=float(roc_auc_score(y, p)),
        average_precision=float(average_precision_score(y, p)),
        macro_f1=float(f1_score(y, prediction, average="macro", zero_division=0)),
        sensitivity=float(tp / (tp + fn)),
        specificity=float(tn / (tn + fp)),
    )


def paired_intervals(y, base, other, patients, repeats, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    values = []
    for _ in range(repeats):
        idx = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        if len(np.unique(y[idx])) == 2:
            values.append(
                roc_auc_score(y[idx], other[idx]) - roc_auc_score(y[idx], base[idx])
            )
    return dict(
        delta_auroc=float(roc_auc_score(y, other) - roc_auc_score(y, base)),
        patient_bootstrap_95=np.percentile(values, [2.5, 97.5]).tolist()
        if values
        else None,
        valid_resamples=len(values),
    )


def compare(
    real_path,
    synth_path,
    dest,
    steps=500,
    batch=16,
    mix=0.5,
    seeds=(41, 42, 43),
    bootstrap=1000,
    device_name="auto",
    split="test",
):
    if steps < 1 or batch < 2 or not 0 < mix < 1 or bootstrap < 1 or not seeds:
        raise ValueError("Invalid experiment settings")
    device = choose_device(device_name)
    test, fake = cohorts(real_path, synth_path, split)
    train, _ = cohorts(real_path, synth_path, "train")
    y = np.array([int(r["label"] == "PNEUMONIA") for r in test])
    patients = np.array([r["patient_id"] for r in test])
    if len(np.unique(y)) != 2 or set(r["label"] for r in fake) != {
        "NORMAL",
        "PNEUMONIA",
    }:
        raise ValueError(
            "Binary utility requires both classes in synthetic and held-out data"
        )

    def key(r):
        return r["label"], r["view"]

    pools = {}
    for source, rows in [("real", train), ("synthetic", fake)]:
        pools[source] = {}
        for row in rows:
            pools[source].setdefault(key(row), []).append(row)
    if not set(pools["real"]) <= set(pools["synthetic"]):
        raise ValueError("Generate all training class/view combinations")
    with new_directory(dest) as out:
        results = []
        for seed in seeds:
            predictions = {}
            for arm in ARMS:
                torch.manual_seed(seed)
                model = Probe().to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=0.001)
                # Same per-step requested class/view schedule for all arms, natural real-train prevalence.
                schedule_rng = np.random.default_rng(seed)
                row_rng = np.random.default_rng(seed + 811)
                mix_rng = np.random.default_rng(seed + 1009)
                for _ in range(steps):
                    demand = schedule_rng.integers(len(train), size=batch)
                    source_mask = mix_rng.random(batch) < mix
                    selected = []
                    for j, i in enumerate(demand):
                        use_fake = arm == "synthetic_only" or (
                            arm == "real_plus_synthetic" and source_mask[j]
                        )
                        pool = pools["synthetic" if use_fake else "real"][key(train[i])]
                        selected.append(pool[row_rng.integers(len(pool))])
                    x, target = tensors(selected, device)
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        model(x), target
                    )
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.inference_mode():
                    p = np.concatenate(
                        [
                            model(tensors(test[i : i + batch], device)[0])
                            .sigmoid()
                            .cpu()
                            .numpy()
                            for i in range(0, len(test), batch)
                        ]
                    )
                predictions[arm] = p
                results.append(dict(seed=seed, arm=arm, **scores(y, p)))
            write_rows(
                out / f"predictions_{seed}.csv",
                [
                    dict(
                        patient_id=r["patient_id"],
                        image=r["pixel_sha256"],
                        label=r["label"],
                        **{arm: float(predictions[arm][i]) for arm in ARMS},
                    )
                    for i, r in enumerate(test)
                ],
            )
            json_out(
                out / f"paired_{seed}.json",
                {
                    arm: paired_intervals(
                        y,
                        predictions["real_only"],
                        predictions[arm],
                        patients,
                        bootstrap,
                        seed,
                    )
                    for arm in ARMS[1:]
                },
            )
        write_rows(out / "metrics.csv", results)
        json_out(
            out / "protocol.json",
            dict(
                comparison=comparison_protocol(synth_path),
                train_images=len(train),
                synthetic_pool=len(fake),
                held_out_images=len(test),
                held_out_patients=len(set(patients)),
                split=split,
                steps=steps,
                batch=batch,
                real_plus_synthetic_mix=mix,
                seeds=list(seeds),
                threshold=0.5,
                positive_label="PNEUMONIA",
                bootstrap=bootstrap,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("real")
    p.add_argument("synthetic")
    p.add_argument("output")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--mix", type=float, default=0.5)
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--device", default="auto")
    p.add_argument("--split", choices=["val", "test"], default="test")
    a = p.parse_args()
    compare(
        a.real,
        a.synthetic,
        a.output,
        a.steps,
        a.batch,
        a.mix,
        a.seeds,
        a.bootstrap,
        a.device,
        a.split,
    )
