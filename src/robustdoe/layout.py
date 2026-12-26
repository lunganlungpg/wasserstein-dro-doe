"""Which treatment on which plot, if the plots are not equally reliable."""

from dataclasses import dataclass

import numpy as np

from .ball import Risk, check_radius, gls, robust_estimator, root


@dataclass
class Layout:
    treatment: np.ndarray  # for each plot, -1 for a plot that is left out
    risk: Risk
    radius: float

    @property
    def used(self) -> np.ndarray:
        return np.where(self.treatment >= 0)[0]


def contrasts(t: int, control: bool = False) -> np.ndarray:
    """Rows: all differences of two treatments, or of each treatment and the first."""
    pairs = (
        [(0, j) for j in range(1, t)]
        if control
        else [(i, j) for i in range(t) for j in range(i + 1, t)]
    )
    L = np.zeros((len(pairs), t))
    for r, (i, j) in enumerate(pairs):
        L[r, i], L[r, j] = -1, 1
    return L / np.sqrt(len(pairs))  # so that the risk is the mean over the differences


def inflated(S, radius: float, n: int | None = None) -> np.ndarray:
    """A second moment inside the ball that adds the same uncertainty to every plot."""
    R = root(S) + radius / np.sqrt(n or len(S)) * np.eye(len(S))
    return R @ R


def _variance(P, z, t, LL):
    """Total variance of the contrasts from the precision matrix P of the used plots."""
    X = np.eye(t)[z]
    M = X.T @ P @ X
    try:
        return float(np.sum(np.linalg.inv(M) * LL))
    except np.linalg.LinAlgError:
        return np.inf


def optimise(
    S, counts, radius: float, L=None, starts: int = 3, exact: bool = False, rng=None
) -> Layout:
    """Assign treatments to plots so that the worst-case error is small.

    S: second moment of the errors of all plots, for example from earlier seasons (see
    `moment`). counts: plots for each treatment; fewer plots in total than there are leaves the
    others empty. Pairs of plots are exchanged, first for a quick criterion (generalised least
    squares with `inflated` S), then, if `exact`, for the worst-case error itself.
    """
    check_radius(radius)
    S = np.asarray(S, float)
    rng = rng or np.random.default_rng(0)
    if min(counts) < 1:
        raise ValueError("every treatment needs at least one plot")
    t, c, n = len(counts), len(S), int(np.sum(counts))
    if n > c:
        raise ValueError("more plots needed than there are")
    L = contrasts(t) if L is None else np.atleast_2d(np.asarray(L, float))
    LL = L.T @ L
    Q = inflated(S, radius, n) + 1e-9 * np.trace(S) / c * np.eye(c)
    whole = np.linalg.inv(Q) if n == c else None

    def quick(z):
        u = z >= 0
        P = whole if whole is not None else np.linalg.inv(Q[np.ix_(u, u)])
        return _variance(P, z[u], t, LL)

    def true(z):
        u = z >= 0
        return robust_estimator(np.eye(t)[z[u]], S[np.ix_(u, u)], radius, L, tol=1e-3).value

    def improve(z, f):
        value, moved = f(z), True
        while moved:
            moved = False
            for i in rng.permutation(c):
                for j in range(c):
                    if z[i] == z[j]:
                        continue
                    z[i], z[j] = z[j], z[i]
                    v = f(z)
                    if v < value * (1 - 1e-6):
                        value, moved = v, True
                    else:
                        z[i], z[j] = z[j], z[i]
        return value

    labels = np.r_[np.repeat(np.arange(t), counts), np.full(c - n, -1)]
    best = None
    for _ in range(starts):
        z = rng.permutation(labels)
        value = improve(z, quick)
        if best is None or value < best[0]:
            best = (value, z.copy())
    z = best[1]
    if exact and radius > 0:
        improve(z, true)
    u = z >= 0
    return Layout(z, robust_estimator(np.eye(t)[z[u]], S[np.ix_(u, u)], radius, L), radius)


def moment(E) -> np.ndarray:
    """Second moment of the errors from residuals E (seasons, plots).

    The mean of each season is removed first, because a season effect hits all treatments alike.
    A common effect of average size is put back: it does not change any contrast, and without
    it the matrix could not be inverted.

    Missing yields (NaN) are allowed: each entry is the mean over the seasons in which both plots
    were measured, and the result is moved to the nearest valid second moment.
    """
    E = np.atleast_2d(np.asarray(E, float))
    seen = np.isfinite(E)
    together = seen.T.astype(float) @ seen
    if not seen.any(1).all() or together.min() < 1:
        raise ValueError("every two plots must have been measured together in some season")
    E = np.where(seen, E - np.nanmean(E, 1, keepdims=True), 0)
    S = E.T @ E / together
    if not seen.all():
        w, V = np.linalg.eigh(S)
        S = (V * np.maximum(w, 0)) @ V.T
    return S + np.trace(S) / S.size


def choose_radius(E, treatment, grid=None, L=None) -> tuple[float, dict[float, float]]:
    """Radius with the smallest squared error in seasons that were left out one by one.

    E: residuals (seasons, plots). treatment: a layout to try it on. It must not have been
    optimised with the same residuals; take a random one. The estimator is generalised least
    squares with the `inflated` moment, as in the search for layouts.
    """
    E, z = np.asarray(E, float), np.asarray(treatment)
    if len(E) < 3:
        raise ValueError("at least three seasons are needed")
    u, t = z >= 0, z.max() + 1
    L = contrasts(t) if L is None else np.atleast_2d(L)
    n = int(u.sum())
    size = np.sqrt(np.trace(moment(E)[np.ix_(u, u)]))
    grid = (
        [size * g for g in (0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 3.0)]
        if grid is None
        else list(grid)
    )
    score = dict.fromkeys(map(float, grid), 0.0)
    used = [k for k in range(len(E)) if len(set(z[u & np.isfinite(E[k])])) == t]
    if not used:
        raise ValueError("no season has a yield for every treatment")
    for k in used:
        m = u & np.isfinite(E[k])  # the plots measured in the season that is left out
        S, X = moment(np.delete(E, k, 0))[np.ix_(m, m)], np.eye(t)[z[m]]
        for r in score:
            C, _ = gls(X, inflated(S, r, n), L)
            score[r] += float(((C @ E[k, m]) ** 2).sum()) / len(used)
    return min(score, key=score.get), score
