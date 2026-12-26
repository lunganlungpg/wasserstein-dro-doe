"""Independent errors from one unknown distribution: what the ball changes, and what it does not."""

import numpy as np


def worst_sd(sample, radius: float) -> float:
    """Largest standard deviation within Wasserstein-2 distance `radius` of the sample.

    It is sd + radius, reached by stretching the sample around its mean. The variance of every
    linear estimator is this number squared times a factor that depends on the design alone. So
    for independent, identically distributed errors the best design is the same for every radius.
    """
    return float(np.std(sample) + radius)


def huber(y, k: float = 1.345, steps: int = 30) -> np.ndarray:
    """Huber's estimate of the centre along the last axis, scale from the median deviation."""
    y = np.asarray(y, float)
    m = np.median(y, -1, keepdims=True)
    s = np.maximum(1.4826 * np.median(np.abs(y - m), -1, keepdims=True), 1e-12)
    for _ in range(steps):
        w = np.minimum(1, k * s / np.maximum(np.abs(y - m), 1e-300))
        m = (w * y).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)
    return m[..., 0]


def group_centres(y, counts, robust: bool = True, k: float = 1.345, steps: int = 30) -> np.ndarray:
    """Centres of consecutive groups along the last axis, with one scale for all groups.

    robust=False gives the means.
    """
    y = np.asarray(y, float)
    parts = np.split(y, np.cumsum(counts)[:-1], -1)
    if not robust:
        return np.stack([p.mean(-1) for p in parts], -1)
    start = [np.median(p, -1, keepdims=True) for p in parts]
    dev = np.concatenate([np.abs(p - m) for p, m in zip(parts, start)], -1)
    s = np.maximum(1.4826 * np.median(dev, -1, keepdims=True), 1e-12)
    out = []
    for p, m in zip(parts, start):
        for _ in range(steps):
            w = np.minimum(1, k * s / np.maximum(np.abs(p - m), 1e-300))
            m = (w * p).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)
        out.append(m[..., 0])
    return np.stack(out, -1)
