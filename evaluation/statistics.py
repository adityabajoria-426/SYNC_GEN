"""FID via the empirical covariance factors; raw unbiased polynomial-kernel KID."""

import numpy as np
from scipy import linalg


def frechet(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if min(len(x), len(y)) < 2:
        raise ValueError("Two observations per distribution required")
    mx, my = x.mean(0), y.mean(0)
    a, b = (x - mx) / np.sqrt(len(x) - 1), (y - my) / np.sqrt(len(y) - 1)
    if max(len(a), len(b)) <= a.shape[1]:
        # The nuclear norm of A B^T equals the covariance square-root trace.
        cross = linalg.svdvals(a @ b.T).sum()
    else:
        ca, cb = a.T @ a, b.T @ b
        e, v = linalg.eigh(ca)
        root = (v * np.sqrt(np.maximum(e, 0))) @ v.T
        mid = root @ cb @ root
        cross = np.sqrt(np.maximum(linalg.eigvalsh((mid + mid.T) / 2), 0)).sum()
    return float(
        max(0, np.sum((mx - my) ** 2) + np.sum(a * a) + np.sum(b * b) - 2 * cross)
    )


def polynomial_mmd(x, y):
    def kernel(a, b):
        return (1 + (a @ b.T) / a.shape[1]) ** 3

    xx, yy, xy = kernel(x, x), kernel(y, y), kernel(x, y)
    return (
        (xx.sum() - xx.trace()) / (len(x) * (len(x) - 1))
        + (yy.sum() - yy.trace()) / (len(y) * (len(y) - 1))
        - 2 * xy.mean()
    )


def metrics(x, y, seed):
    rng = np.random.default_rng(seed)
    n = min(100, len(x), len(y))
    if n < 2:
        raise ValueError("Need at least two observations per metric group")
    x, y = x.astype(np.float64), y.astype(np.float64)
    repeats = 1 if len(x) == len(y) == n else 50
    values = [
        polynomial_mmd(
            x[rng.choice(len(x), n, replace=False)],
            y[rng.choice(len(y), n, replace=False)],
        )
        for _ in range(repeats)
    ]
    return dict(
        frechet=frechet(x, y),
        polynomial_mmd_unbiased=float(np.mean(values)),
        subset_size=n,
        subsets=repeats,
        subset_sd=float(np.std(values, ddof=1)) if repeats > 1 else None,
    )
