"""Worked examples. `python examples/run.py` rewrites results/ and assets/ (about 10 minutes).

--quick runs small versions and does not touch the stored files.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import figstyle as fs
import numpy as np

import robustdoe as R

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

ROWS, COLS = 4, 6
PLOTS = ROWS * COLS
KINDS = ("normal", "heavy tails", "skewed")
RADII = (0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 3.0, 10.0)


def field(rng):
    """Neighbouring plots are correlated; four plots have three times the spread."""
    y, x = np.divmod(np.arange(PLOTS), COLS)
    K = 0.7 * 0.6 ** (abs(x[:, None] - x) + abs(y[:, None] - y)) + 0.3 * np.eye(PLOTS)
    sd = np.ones(PLOTS)
    sd[rng.permutation(PLOTS)[:4]] = 3
    return np.linalg.cholesky(K), sd


def seasons(root, sd, m, kind, rng):
    """Residuals of m past seasons (or of the seasons to come), each plot with variance sd^2."""
    G = rng.normal(size=(m, PLOTS)) @ root.T
    if kind == "heavy tails":  # t distribution with 3 degrees of freedom
        G = G / np.sqrt(rng.chisquare(3, size=G.shape))
    if kind == "skewed":  # lognormal
        G = (np.exp(G) - np.exp(0.5)) / np.sqrt((np.e - 1) * np.e)
    return G * sd


def shrunk(E):
    """Ledoit and Wolf (2004): the observed moment pulled towards equal, independent plots."""
    S, n = R.moment(E), PLOTS
    E = E - E.mean(1, keepdims=True)
    mu = np.trace(S) / n * np.eye(n)
    d = ((S - mu) ** 2).sum()
    b = min(d, sum(((np.outer(e, e) - E.T @ E / len(E)) ** 2).sum() for e in E) / len(E) ** 2)
    return b / d * mu + (1 - b / d) * S


def one_field(job):
    m, kind, counts, rep = job
    rng = np.random.default_rng([m, KINDS.index(kind), len(counts), sum(counts), rep])
    root, sd = field(rng)
    E = seasons(root, sd, m, kind, rng)
    truth = R.moment(seasons(root, sd, 20_000, kind, rng))
    S, t, n, L = R.moment(E), len(counts), sum(counts), R.contrasts(len(counts))
    z0 = rng.permutation(np.r_[np.repeat(np.arange(t), counts), np.full(PLOTS - n, -1)])

    def error(z, Q=None):
        u = z >= 0
        X = np.eye(t)[z[u]]
        C = L @ np.linalg.pinv(X) if Q is None else R.gls(X, Q[np.ix_(u, u)], L)[0]
        return float(np.sum((C @ truth[np.ix_(u, u)]) * C))

    size = np.sqrt(np.trace(S))
    weak = R.inflated(S, 1e-3 * size)
    r, _ = R.choose_radius(E, z0)
    robust = R.inflated(S, r * np.sqrt(PLOTS / n))
    out = {
        "random layout, plain means": error(z0),
        "random layout, robust weights": error(z0, robust),
    }
    for name, Q in (
        ("observed moment trusted", weak),
        ("Ledoit-Wolf shrinkage", shrunk(E)),
        ("Wasserstein ball", robust),
        ("true moment known", truth),
    ):
        z = R.optimise(Q, counts, 0.0, starts=2, rng=rng).treatment
        out[name] = error(z, Q)
        if name in ("Wasserstein ball", "true moment known"):
            out[name + ", plain means"] = error(z)
    curve = [error(z0, R.inflated(S, g * size)) for g in RADII]
    return (m, kind, n), out, curve, r / size


def learn():
    """Mean squared error of all differences after learning from past seasons, against plain means."""
    reps = 2 if QUICK else 100
    jobs = [
        (m, k, [6] * 4, r)
        for m in ((5,) if QUICK else (5, 10, 20))
        for k in KINDS
        for r in range(reps)
    ]
    jobs += [
        (m, "heavy tails", [5] * 4, r)
        for m in ((5,) if QUICK else (5, 10, 20))
        for r in range(reps)
    ]
    res = {}
    with ProcessPoolExecutor(2) as pool:
        for key, out, curve, r in pool.map(one_field, jobs, chunksize=2):
            res.setdefault(key, []).append((out, curve, r))
    rows, curves = [], []
    for (m, kind, n), v in res.items():
        base = np.array([o["random layout, plain means"] for o, _, _ in v])
        row = dict(seasons=m, errors=kind, plots_used=n)
        for name in v[0][0]:
            row[name] = 100 * float(np.mean([o[name] for o, _, _ in v] / base))
        rows.append(row)
        rel = np.mean([np.array(c) / b for (_, c, _), b in zip(v, base)], 0)
        curves += [
            dict(seasons=m, errors=kind, plots_used=n, radius=g, error=100 * float(e))
            for g, e in zip(RADII, rel)
        ]
    fs.table("learning", rows, 3)
    fs.table("radius", curves, 3)
    return rows, curves


def tails():
    """Independent errors: does a heavy tail change the best number of control plots?"""
    rng = np.random.default_rng(0)
    draw = {
        "normal": lambda s: rng.normal(size=s),
        "t, 3 df": lambda s: rng.standard_t(3, s),
        "t, 2.1 df": lambda s: rng.standard_t(2.1, s),
        "lognormal": lambda s: np.exp(rng.normal(size=s)),
        "5 % outliers": lambda s: rng.normal(size=s) * np.where(rng.random(s) < 0.05, 8, 1),
    }
    rows = []
    for name, f in draw.items():
        got = {}
        for control in (12, 20) if QUICK else (8, 12, 16, 20, 24, 28, 36):
            counts = [control, *[(60 - control) // 4] * 4]
            y = f((500 if QUICK else 20_000, sum(counts)))
            for robust in (False, True):
                g = R.group_centres(y, counts, robust)
                got[robust, control] = float(np.mean((g[:, 1:] - g[:, :1]) ** 2))
        best = {r: min((v, c) for (q, c), v in got.items() if q == r) for r in (False, True)}
        rows.append(dict(errors=name, best_control_means=best[False][1], best_control_huber=best[True][1],
                         huber_error=100 * best[True][0] / best[False][0], equal_means=100 * got[False, 12] / best[False][0]))  # fmt: skip
    fs.table("tails", rows, 3)


def picture():
    rng = np.random.default_rng(3)
    root, sd = field(rng)
    E = seasons(root, sd, 8, "heavy tails", rng)
    S = R.moment(E)
    r, _ = R.choose_radius(E, rng.permutation(np.r_[np.repeat(np.arange(4), 5), [-1] * 4]))
    d = R.optimise(S, [5] * 4, r, rng=rng)
    seen = E.std(0)
    return seen.reshape(ROWS, COLS), d.treatment.reshape(ROWS, COLS), sd.reshape(ROWS, COLS)


def main():
    rows, curves = learn()
    tails()
    if not QUICK:
        draw(rows, curves)


def draw(rows, curves):
    seen, z, sd = picture()
    fig, ax = fs.plt.subplots(1, 3, figsize=(12.5, 3.7), width_ratios=[1, 1.1, 1.1])
    names = [["ABCD"[k] if k >= 0 else "" for k in r] for r in z]
    fs.layout(
        ax[0],
        names,
        "Learned from 8 seasons: the darker, the more\nvariable a plot was. Empty plots are left out.",
        np.clip(seen / seen.max(), 0, 1),
        fs.ORANGE,
    )
    for (i, j), s in np.ndenumerate(sd):
        if s > 1:
            ax[0].add_patch(
                fs.plt.Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, fill=False, ec="#191919", lw=1.6)
            )
    ax[0].text(0, ROWS + 0.35, "Black frames: truly variable plots", fontsize=8.5)
    for kind, c in zip(KINDS, (fs.GREY, fs.BLUE, fs.ORANGE)):
        q = [
            r
            for r in curves
            if r["seasons"] == 10 and r["errors"] == kind and r["plots_used"] == PLOTS
        ]
        ax[1].plot(
            [r["radius"] for r in q],
            [r["error"] for r in q],
            "o-",
            ms=4,
            color=c,
            label=kind,
        )
    ax[1].axhline(100, color="#191919", lw=1, ls=":")
    ax[1].set_xscale("log")
    ax[1].set(
        xlabel="radius / observed spread",
        ylabel="squared error, % of plain means",
        title="Weights learned from 10 seasons, random layout",
    )
    ax[1].title.set_fontsize(10)
    ax[1].legend(fontsize=8)
    q = [r for r in rows if r["errors"] == "heavy tails" and r["plots_used"] == PLOTS]
    for name, c, m in (
        ("observed moment trusted", fs.GREY, "x"),
        ("Ledoit-Wolf shrinkage", fs.ORANGE, "s"),
        ("Wasserstein ball", fs.BLUE, "o"),
        ("true moment known", fs.GREEN, "^"),
    ):
        ax[2].plot([r["seasons"] for r in q], [r[name] for r in q], m + "-", color=c, label=name)
    ax[2].axhline(100, color="#191919", lw=1, ls=":")
    ax[2].set(
        xlabel="past seasons",
        ylabel="squared error, % of plain means",
        title="Layout and weights, heavy tails",
        ylim=(0, 118),
        xticks=[5, 10, 20],
    )
    ax[2].title.set_fontsize(10)
    ax[2].legend(fontsize=8, loc="lower left")
    fs.save(fig, "robust")


if __name__ == "__main__":
    main()
