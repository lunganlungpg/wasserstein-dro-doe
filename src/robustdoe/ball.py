"""The worst error distribution within a Wasserstein distance of the observed one."""

from dataclasses import dataclass

import numpy as np


def check_radius(radius: float) -> None:
    if not radius >= 0:
        raise ValueError("the radius is a distance and cannot be negative")


def root(S) -> np.ndarray:
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.T


def distance(S, T) -> float:
    """Wasserstein-2 distance of two centred normal distributions (Gelbrich 1990)."""
    R = root(S)
    d2 = np.trace(S) + np.trace(T) - 2 * np.trace(root(R @ T @ R))
    return float(np.sqrt(max(d2, 0)))


def worst_case(A, S, radius: float) -> tuple[float, np.ndarray]:
    """Largest E[e' A e] over all distributions of e within `radius` of one with E[e e'] = S.

    Holds for every distribution with this second moment, also skewed and heavy-tailed ones.
    Returns the value and the second moment of a distribution that reaches it.
    """
    check_radius(radius)
    A, S = np.asarray(A, float), np.asarray(S, float)
    a, V = np.linalg.eigh((A + A.T) / 2)
    a = np.maximum(a, 0)
    top = a[-1]
    if radius <= 0 or top <= 0:
        return float(np.sum(A * S)), S.copy()
    s = np.maximum(np.einsum("ij,ij->j", V, S @ V), 0)
    used = lambda g: float((s * (a / (g - a)) ** 2).sum())  # squared distance moved  # noqa: E731
    lo, hi = top * (1 + 1e-9), top * 2
    while used(hi) > radius**2:
        hi = top + 2 * (hi - top)
    rest = 0.0
    if used(lo) <= radius**2:  # no spread yet in the worst direction: add it there
        g, rest = lo, radius**2 - used(lo)
    else:
        for _ in range(100):
            g = (lo + hi) / 2
            lo, hi = (g, hi) if used(g) > radius**2 else (lo, g)
        g = hi
    M = (V * (g / (g - a))) @ V.T
    W = M @ S @ M + rest * np.outer(V[:, -1], V[:, -1])
    return float(np.sum(A * W)), (W + W.T) / 2


@dataclass
class Risk:
    """value: worst mean squared error. weights: estimator C, estimate = C y. moment: the worst
    second moment of the errors. gap: proven distance to the best possible estimator."""

    value: float
    weights: np.ndarray
    moment: np.ndarray
    gap: float


def gls(X, S, L) -> tuple[np.ndarray, float]:
    """Best linear unbiased estimator of L b for error moment S, and its total variance."""
    SiX = np.linalg.solve(S, X)
    C = L @ np.linalg.solve(X.T @ SiX, SiX.T)
    return C, float(np.sum((C @ S) * C))


def robust_estimator(X, S, radius: float, L=None, steps: int = 200, tol: float = 1e-4) -> Risk:
    """Linear unbiased estimator of L b with the smallest worst-case squared error.

    The order of min and max can be exchanged, so it is the generalised least squares estimator
    for the least favourable second moment, which a Frank-Wolfe search finds. radius = 0 is
    plain generalised least squares with S.
    """
    check_radius(radius)
    X, S = np.asarray(X, float), np.asarray(S, float)
    L = np.eye(X.shape[1]) if L is None else np.atleast_2d(np.asarray(L, float))
    n = len(X)
    if radius <= 0:
        C, v = gls(X, S + 1e-10 * np.trace(S) / n * np.eye(n), L)
        return Risk(v, C, S, 0.0)
    W = root(S) + radius / np.sqrt(n) * np.eye(n)
    W = W @ W  # on the border of the ball and invertible
    best = None
    for _ in range(steps):
        C, low = gls(X, W, L)
        high, T = worst_case(C.T @ C, S, radius)
        if best is None or high < best.value:
            best = Risk(high, C, W, high - low)
        best.gap = min(best.gap, best.value - low)
        if best.gap <= tol * best.value:
            break
        D = T - W
        lo, hi = 0.0, 1.0
        for _ in range(12):  # the variance is concave along the line: find where it is flat
            m = (lo + hi) / 2
            Cm, _ = gls(X, W + m * D, L)
            lo, hi = (m, hi) if np.sum((Cm @ D) * Cm) > 0 else (lo, m)
        W = W + (lo + hi) / 2 * D
    return best


def worst_risk(X, C, S, radius: float) -> float:
    """Worst mean squared error of a given estimator C (with C X = L)."""
    return worst_case(C.T @ C, S, radius)[0]
