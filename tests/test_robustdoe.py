import itertools

import numpy as np
import pytest

import robustdoe as R


def spd(n, rng, rank=None):
    B = rng.normal(size=(n, rank or n))
    return B @ B.T / (rank or n)


def random_in_ball(S, radius, rng):
    """Second moment after moving a sample with moment S by at most `radius`."""
    n = len(S)
    Z = (
        np.linalg.cholesky(S + 1e-12 * np.eye(n))
        @ np.linalg.qr(rng.normal(size=(3 * n, n)))[0].T
        * np.sqrt(3 * n)
    )
    M = rng.normal(size=(n, n)) * rng.choice([0, 1])
    move = M @ Z + rng.normal(size=Z.shape) * rng.choice([0, 1])
    size = np.sqrt((move**2).sum(0).mean())
    if size > 0:
        move *= radius / size
    Y = Z + move
    return Y @ Y.T / Z.shape[1]


def test_distance_is_a_metric_with_known_values():
    rng = np.random.default_rng(0)
    A, B, C = (spd(4, rng) for _ in range(3))
    assert R.distance(A, A) == pytest.approx(0, abs=1e-6)
    assert R.distance(A, B) == pytest.approx(R.distance(B, A))
    assert R.distance(A, C) <= R.distance(A, B) + R.distance(B, C) + 1e-9
    a, b = np.array([1.0, 4, 9]), np.array([4.0, 4, 1])
    assert R.distance(np.diag(a), np.diag(b)) == pytest.approx(
        np.sqrt(((np.sqrt(a) - np.sqrt(b)) ** 2).sum())
    )


@pytest.mark.parametrize("rank", [None, 2])
@pytest.mark.parametrize("radius", [0.1, 1.0, 10.0])
def test_worst_case_is_reached_and_not_exceeded(rank, radius):
    rng = np.random.default_rng(1)
    S, B = spd(5, rng, rank), rng.normal(size=(2, 5))
    A = B.T @ B
    value, T = R.worst_case(A, S, radius)
    assert np.sum(A * T) == pytest.approx(value)
    assert R.distance(S, T) == pytest.approx(radius, rel=1e-3)
    for _ in range(300):
        assert np.sum(A * random_in_ball(S, radius, rng)) <= value * (1 + 1e-6)


def test_worst_case_for_one_contrast_has_a_closed_form():
    """(sqrt(a' S a) + radius |a|)^2"""
    rng = np.random.default_rng(2)
    S, a = spd(6, rng), rng.normal(size=6)
    v, _ = R.worst_case(np.outer(a, a), S, 0.7)
    assert v == pytest.approx((np.sqrt(a @ S @ a) + 0.7 * np.linalg.norm(a)) ** 2, rel=1e-6)


def test_worst_case_direction_without_observed_spread():
    A, S = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    v, T = R.worst_case(A, S, 0.5)
    assert v == pytest.approx(0.25) and R.distance(S, T) == pytest.approx(0.5, rel=1e-4)


def test_robust_estimator_is_a_saddle_point():
    rng = np.random.default_rng(3)
    S, X, L = spd(9, rng), np.eye(3)[np.arange(9) % 3], R.contrasts(3)
    for radius in (0.2, 1.0, 4.0):
        k = R.robust_estimator(X, S, radius, L, steps=1000)
        assert np.allclose(k.weights @ X, L)
        assert k.gap <= 2e-3 * k.value
        assert R.worst_risk(X, k.weights, S, radius) == pytest.approx(k.value)
        others = [L @ np.linalg.pinv(X), R.gls(X, S, L)[0]]
        N = np.eye(9) - X @ np.linalg.pinv(X)
        others += [k.weights + 0.05 * rng.normal(size=(3, 9)) @ N for _ in range(50)]
        for C in others:
            assert R.worst_risk(X, C, S, radius) >= k.value - k.gap - 1e-9


def test_limits_of_the_radius():
    rng = np.random.default_rng(4)
    S, X, L = spd(8, rng), np.eye(2)[np.arange(8) % 2], R.contrasts(2)
    assert np.allclose(R.robust_estimator(X, S, 0, L).weights, R.gls(X, S, L)[0], atol=1e-5)
    far = R.robust_estimator(X, S, 1e4, L).weights
    assert np.allclose(far, L @ np.linalg.pinv(X), atol=1e-2)  # plain means


def test_only_the_second_moment_matters():
    """A skewed sample and a normal one with the same second moment have the same worst case."""
    rng = np.random.default_rng(5)
    E = rng.exponential(size=(4000, 3)) - 1
    S = E.T @ E / 4000
    A = np.array([[2.0, 0.3, 0], [0.3, 1, 0], [0, 0, 0.5]])
    v, T = R.worst_case(A, S, 0.4)
    a, V = np.linalg.eigh(A)
    used = lambda g: ((V.T @ E.T) ** 2).mean(1) @ (a / (g - a)) ** 2  # noqa: E731
    lo, hi = a[-1] * 1.0001, a[-1] * 100
    for _ in range(100):
        g = (lo + hi) / 2
        lo, hi = (g, hi) if used(g) > 0.16 else (lo, g)
    moved = E @ ((V * (g / (g - a))) @ V.T)  # the optimal transport map, applied to the sample
    assert ((moved - E) ** 2).sum(1).mean() == pytest.approx(0.16, rel=1e-6)
    assert np.einsum("ij,jk,ik->i", moved, A, moved).mean() == pytest.approx(v, rel=1e-6)


def test_independent_errors_stretch_the_sd():
    rng = np.random.default_rng(6)
    x = rng.standard_t(3, 500)
    assert R.worst_sd(x, 0.3) == pytest.approx(x.std() + 0.3)
    worst = x.mean() + (x - x.mean()) * (1 + 0.3 / x.std())
    assert np.sqrt(((worst - x) ** 2).mean()) == pytest.approx(0.3)
    assert worst.std() == pytest.approx(R.worst_sd(x, 0.3))
    for _ in range(200):
        d = rng.normal(size=500) + rng.normal() * x
        y = x + 0.3 * d / np.sqrt((d**2).mean())
        assert y.std() <= R.worst_sd(x, 0.3) + 1e-9


def test_layout_against_all_layouts():
    rng = np.random.default_rng(7)
    S, L = spd(6, rng) + np.diag([3, 0, 0, 0, 0, 3.0]), R.contrasts(2)
    for radius in (0.3, 1.5):
        values = []
        for a in itertools.combinations(range(6), 2):
            for b in itertools.combinations([i for i in range(6) if i not in a], 2):
                z = np.full(6, -1)
                z[list(a)], z[list(b)] = 0, 1
                u = z >= 0
                values.append(
                    R.robust_estimator(np.eye(2)[z[u]], S[np.ix_(u, u)], radius, L, tol=1e-3).value
                )
        quick = R.optimise(S, [2, 2], radius)
        exact = R.optimise(S, [2, 2], radius, exact=True)
        assert exact.risk.value <= min(values) * 1.02
        assert quick.risk.value <= min(values) * 1.15
        assert len(exact.used) == 4


def test_unreliable_plots_are_left_out():
    S = np.eye(12)
    S[[2, 7], [2, 7]] = 25.0
    d = R.optimise(S, [5, 5], 1.0)
    assert set(np.where(d.treatment < 0)[0]) == {2, 7}
    far = R.optimise(S, [5, 5], 1e6)  # a huge radius trusts no observed difference
    assert np.allclose(np.abs(far.risk.weights).max(1), 0.2, atol=0.01)


def test_moment_ignores_season_effects():
    rng = np.random.default_rng(8)
    E, L = rng.normal(size=(7, 6)), R.contrasts(3)
    A, B = R.moment(E), R.moment(E + rng.normal(size=(7, 1)) * 10)
    assert np.allclose(A, B) and np.linalg.matrix_rank(A) >= 6
    X = np.eye(3)[np.arange(6) % 3]
    C = L @ np.linalg.pinv(X)
    assert np.sum((C @ A) * C) == pytest.approx(((C @ E.T) ** 2).sum() / 7)


def test_radius_from_left_out_seasons():
    rng = np.random.default_rng(9)
    z = rng.permutation(np.repeat(range(3), 4))
    r, score = R.choose_radius(rng.normal(size=(6, 12)), z)
    assert r in score and score[r] == min(score.values())
    small = min(score)
    # equal and independent plots: trusting the few observed seasons is worst
    assert score[small] == max(score.values())
    with pytest.raises(ValueError, match="three seasons"):
        R.choose_radius(np.zeros((2, 12)), z)


def test_huber():
    y = np.array([1.0, 2, 3, 4, 100])
    m = R.huber(y)
    assert 2.5 < m < 4.5
    s = 1.4826  # median absolute deviation 1
    assert np.clip((y - m) / s, -1.345, 1.345).sum() == pytest.approx(0, abs=1e-6)
    g = R.group_centres(np.r_[y, y + 10], [5, 5])
    assert g[1] - g[0] == pytest.approx(10)
    assert np.allclose(R.group_centres(y, [2, 3], robust=False), [1.5, 107 / 3])


def test_seasons_with_missing_yields():
    rng = np.random.default_rng(8)
    B = rng.normal(size=(6, 6))
    E = rng.normal(size=(4000, 6)) @ B.T
    gaps = np.where(rng.random(E.shape) < 0.1, np.nan, E)
    # compare what matters: the variance of every contrast between two plots
    pairs = [(i, j) for i in range(6) for j in range(i)]

    def variances(S):
        return np.array([S[i, i] + S[j, j] - 2 * S[i, j] for i, j in pairs])

    assert np.allclose(variances(R.moment(gaps)), variances(R.moment(E)), rtol=0.12)
    assert np.linalg.eigvalsh(R.moment(gaps[:8]))[0] > -1e-9
    r, score = R.choose_radius(gaps[:12] + 50, [0, 1, 2, 0, 1, 2])
    assert np.isfinite(list(score.values())).all() and r in score


def test_impossible_input_is_reported():
    S = np.eye(6)
    with pytest.raises(ValueError, match="negative"):
        R.optimise(S, [3, 3], -1)
    with pytest.raises(ValueError, match="negative"):
        R.worst_risk(np.eye(6), np.eye(6), S, float("nan"))
    with pytest.raises(ValueError, match="at least one plot"):
        R.optimise(S, [3, 3, 0], 1)
    with pytest.raises(ValueError, match="measured together"):
        R.moment([[1, 2, np.nan], [1, 2, np.nan]])
