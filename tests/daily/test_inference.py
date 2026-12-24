import itertools
import socket

import numpy as np
import pytest
from scipy import linalg

from componergy.daily.models import heat_only, inference


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network use in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def small_design(sizes, seed=1):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    n = len(groups)
    z = rng.normal(size=n) + rng.normal(size=len(sizes))[groups]
    x = np.column_stack([np.ones(n), rng.normal(size=n), z])
    y = x @ [2.0, 1.0, 0.3] + rng.normal(size=len(sizes))[groups] + rng.normal(size=n)
    return x, y, groups


def coefficients(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def test_natural_basis_matches_the_heat_only_version():
    values = np.random.default_rng(0).uniform(10, 40, 200)
    knots = inference.spline_knots(values, 4)
    assert np.array_equal(knots, heat_only.spline_knots(values, 4))
    assert np.array_equal(inference.natural_basis(values, knots), heat_only.natural_basis(values, knots))


def test_cr2_and_satterthwaite_match_the_explicit_matrices():
    x, y, groups = small_design([6, 7, 8, 5, 9])
    out = inference.sandwich_methods(x, 2, groups, y[:, None], [0.0])["I-1"][0.0]
    bread = np.linalg.inv(x.T @ x)
    maker = np.eye(len(y)) - x @ bread @ x.T
    contrast = bread[:, 2]
    rows = [np.flatnonzero(groups == g) for g in range(5)]
    adjust = [np.real(linalg.sqrtm(np.linalg.inv(maker[np.ix_(i, i)]))) for i in rows]
    e = maker @ y
    meat = sum(np.outer(x[i].T @ a @ e[i], x[i].T @ a @ e[i]) for i, a in zip(rows, adjust))
    se = np.sqrt((bread @ meat @ bread)[2, 2])
    gram = np.array([[contrast @ x[i].T @ a @ maker[np.ix_(i, j)] @ b @ x[j] @ contrast for j, b in zip(rows, adjust)] for i, a in zip(rows, adjust)])
    df = np.trace(gram) ** 2 / (gram**2).sum()
    assert inference.cr2(x, 2, groups)[2] == pytest.approx(df, rel=1e-8)
    estimate = coefficients(x, y)[2]
    lo, hi = inference.t_bounds(estimate, se, df)
    assert out["estimate"][0] == pytest.approx(estimate)
    assert (out["lo"][0], out["hi"][0]) == pytest.approx((lo, hi))


def test_bell_mccaffrey_df_of_a_balanced_mean_is_g_minus_one():
    groups = np.repeat(np.arange(9), 12)
    assert inference.cr2(np.ones((108, 1)), 0, groups)[2] == pytest.approx(8.0)


def test_cr3_matches_the_jackknife_of_heat_only():
    x, y, groups = small_design([6, 7, 8, 5, 9])
    out = inference.sandwich_methods(x, 2, groups, y[:, None], [0.0])
    full, error, count = heat_only.jackknife(lambda keep: coefficients(x[keep], y[keep])[2], groups)
    for name, df in (("I-2 (G-1)", count - 1), ("I-2 (BM df)", inference.cr2(x, 2, groups)[2])):
        lo, hi = inference.t_bounds(float(full), float(error), df)
        assert (out[name][0.0]["lo"][0], out[name][0.0]["hi"][0]) == pytest.approx((lo, hi))


def cluster_t(x, y, groups, column, value):
    beta = coefficients(x, y)
    e = y - x @ beta
    b = np.linalg.pinv(x)[column]
    scores = np.array([b[groups == g] @ e[groups == g] for g in np.unique(groups)])
    count, n, p = len(scores), len(y), x.shape[1]
    se = np.sqrt(count / (count - 1) * (n - 1) / (n - p) * (scores**2).sum())
    return (beta[column] - value) / se


def enumerated_p(x, y, groups, value, weights):
    z = x[:, 2]
    rest = x[:, :2]
    beta = coefficients(rest, y - value * z)
    fitted = rest @ beta + value * z
    u = y - fitted
    observed = abs(cluster_t(x, y, groups, 2, value))
    stars = np.array([abs(cluster_t(x, fitted + v[groups] * u, groups, 2, value)) for v in weights])
    return (stars >= observed * (1 - 1e-9)).mean()


def test_wild_bootstrap_matches_exact_enumeration():
    x, y, groups = small_design([5, 4, 6, 5], seed=3)
    weights = np.array(list(itertools.product(inference.WEBB, repeat=4)))
    estimate = coefficients(x, y)[2]
    grid = [-2.0, -1.0, -0.5, 0.0, 0.3, 1.0, 2.0]
    out = inference.wild_bootstrap(x, 2, groups, y[:, None], weights, grid)
    base = out[0.0]
    assert base["estimate"][0] == pytest.approx(estimate)
    for g in grid:
        assert out[g]["reject"][0] == (enumerated_p(x, y, groups, -g, weights) <= 0.05)
    assert base["cover"][0] == (enumerated_p(x, y, groups, 0.0, weights) > 0.05)
    lo, hi = base["lo"][0], base["hi"][0]
    assert np.isfinite([lo, hi]).all()
    step = 1e-5 * (hi - lo)
    assert enumerated_p(x, y, groups, lo + step, weights) > 0.05 >= enumerated_p(x, y, groups, lo - step, weights)
    assert enumerated_p(x, y, groups, hi - step, weights) > 0.05 >= enumerated_p(x, y, groups, hi + step, weights)


def test_permutation_inversion_matches_brute_force():
    rng = np.random.default_rng(5)
    count, days = 5, 8
    groups = np.repeat(np.arange(count), days)
    d = rng.normal(size=count)[groups] + 0.5 * rng.normal(size=count * days)
    hc = rng.normal(size=count * days)
    x = np.column_stack([np.ones(count * days), hc, hc * d, d])
    y = x @ [1.0, 2.0, 0.4, -1.0] + rng.normal(size=count * days) + rng.normal(size=count)[groups]
    orders = np.array(list(itertools.permutations(range(count))))
    alternatives = [hc * other for other in inference.permuted_d(d, orders)]
    out = inference.permutation(x, 2, groups, iter(alternatives), len(orders), y[:, None], [0.0])[0.0]

    def brute(value):
        target = y - value * x[:, 2]
        observed = abs(cluster_t(x, y, groups, 2, value))
        total = 0
        for column in alternatives:
            trial = x.copy()
            trial[:, 2] = column
            total += abs(cluster_t(trial, target, groups, 2, 0.0)) >= observed * (1 - 1e-9)
        return (1 + total) / (1 + len(orders))

    assert out["estimate"][0] == pytest.approx(coefficients(x, y)[2])
    assert out["cover"][0] == (brute(0.0) > 0.05)
    lo, hi = out["lo"][0], out["hi"][0]
    step = 1e-5 * (hi - lo)
    assert brute(lo + step) > 0.05 >= brute(lo - step)
    assert brute(hi - step) > 0.05 >= brute(hi + step)


def test_permuted_d_moves_whole_summers_or_only_the_part_not_explained_by_year():
    d = np.random.default_rng(6).normal(size=12)
    order = np.array([[2, 0, 1]])
    whole = next(inference.permuted_d(d, order))
    assert np.array_equal(whole.reshape(3, 4), d.reshape(3, 4)[[2, 0, 1]])
    year = np.array([-1.0, 0.0, 1.0])
    part = next(inference.permuted_d(d, order, year))
    means, new = d.reshape(3, 4).mean(axis=1), part.reshape(3, 4).mean(axis=1)
    fitted = np.polyval(np.polyfit(year, means, 1), year)
    assert new == pytest.approx(fitted + (means - fitted)[[2, 0, 1]])
    assert part.reshape(3, 4) - new[:, None] == pytest.approx(d.reshape(3, 4) - means[:, None])
    assert next(inference.permuted_d(d, np.array([[0, 1, 2]]), year)) == pytest.approx(d)


def stage_data(count, days, seed, noise_columns=1):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(count), days)
    n = count * days
    hc = rng.normal(size=n)
    d = rng.normal(size=count)[groups] + 0.5 * rng.normal(size=n)
    other = rng.normal(size=n)
    year = np.arange(count) - count / 2
    y = hc + 0.5 * d + rng.normal(size=(noise_columns, n)) + rng.normal(size=(noise_columns, count))[:, groups]
    y = y + rng.normal(size=(noise_columns, count))[:, groups] * hc * 0.5
    return groups, hc, d, other, year, y.T


def test_two_stage_matches_ordinary_least_squares():
    groups, hc, d, other, year, noise = stage_data(7, 15, 7)
    slopes, kept, absorbed = inference.first_stage(groups, hc, other[:, None], {"linear year": year[groups], "D": d})
    assert kept == ["D"] and absorbed == ["linear year"]
    dummies = (groups[:, None] == np.arange(7)).astype(float)
    first = coefficients(np.column_stack([dummies, dummies * hc[:, None], other, d]), noise[:, 0])[7:14]
    assert slopes @ noise[:, 0] == pytest.approx(first)
    means = np.array([d[groups == g].mean() for g in range(7)])
    z_summer = np.column_stack([np.ones(7), means, year])
    out = inference.second_stage(slopes, z_summer, noise, hc * d, [0.0, 0.7])
    for g in (0.0, 0.7):
        values = slopes @ (noise[:, 0] + g * hc * d)
        beta = coefficients(z_summer, values)
        rss = ((values - z_summer @ beta) ** 2).sum()
        se = np.sqrt(rss / 4 * np.linalg.inv(z_summer.T @ z_summer)[1, 1])
        lo, hi = inference.t_bounds(beta[1], se, 4)
        assert (out[g]["estimate"][0], out[g]["lo"][0], out[g]["hi"][0]) == pytest.approx((beta[1], lo, hi))


def all_methods(x, groups, hc, d, other, year, noise, draws, orders, grid):
    out = inference.sandwich_methods(x, 2, groups, noise, grid)
    weights = inference.webb_weights(draws, len(year), np.random.default_rng(1))
    out["I-3"] = inference.wild_bootstrap(x, 2, groups, noise, weights, grid)
    reorder = inference.reorderings(orders, len(year), np.random.default_rng(2))
    for name, trend in (("I-5", None), ("I-6", year)):
        alternatives = (hc * column for column in inference.permuted_d(d, reorder, trend))
        out[name] = inference.permutation(x, 2, groups, alternatives, orders, noise, grid)
    slopes = inference.first_stage(groups, hc, other[:, None], {"D": d})[0]
    means = np.array([d[groups == g].mean() for g in range(len(year))])
    out["I-4"] = inference.second_stage(slopes, np.column_stack([np.ones(len(year)), means, year]), noise, hc * d, grid)
    return out


def full_design(groups, hc, d, other, year):
    return np.column_stack([np.ones(len(hc)), hc, hc * d, d, other, year[groups]])


def test_the_estimate_of_g_does_not_depend_on_the_main_effect_of_d():
    groups, hc, d, other, year, noise = stage_data(9, 20, 8, 3)
    x = full_design(groups, hc, d, other, year)
    first = all_methods(x, groups, hc, d, other, year, noise, 99, 99, [0.0])
    second = all_methods(x, groups, hc, d, other, year, noise + 5 * d[:, None], 99, 99, [0.0])
    for name in first:
        for key in ("estimate", "lo", "hi"):
            assert first[name][0.0][key] == pytest.approx(second[name][0.0][key], rel=1e-6, abs=1e-6), (name, key)


def test_shifting_by_the_effect_equals_running_on_shifted_outcomes():
    groups, hc, d, other, year, noise = stage_data(9, 20, 9, 40)
    x = full_design(groups, hc, d, other, year)
    z = hc * d
    shifted = all_methods(x, groups, hc, d, other, year, noise, 199, 199, [0.6])
    direct = all_methods(x, groups, hc, d, other, year, noise + 0.6 * z[:, None], 199, 199, [0.0])
    for name in shifted:
        for key in ("estimate", "lo", "hi", "drop"):
            assert shifted[name][0.6][key] == pytest.approx(direct[name][0.0][key], rel=1e-6), (name, key)
        assert np.array_equal(shifted[name][0.6]["reject"], direct[name][0.0]["reject"]), name


def test_rejection_is_near_five_percent_on_a_balanced_forty_summer_design():
    groups, hc, d, other, year, noise = stage_data(40, 10, 10, 2000)
    x = full_design(groups, hc, d, other, year)
    out = all_methods(x, groups, hc, d, other, year, noise, 399, 399, [0.0])
    for name, result in out.items():
        rate = result[0.0]["reject"].mean()
        assert 0.035 <= rate <= 0.068, (name, rate)
        assert not result[0.0]["failed"].any(), name


def test_the_jackknife_keeps_the_target_when_a_left_out_summer_empties_a_column():
    rng = np.random.default_rng(11)
    groups = np.repeat(np.arange(5), 10)
    day = np.tile(np.arange(10.0) - 4.5, 5)
    target = rng.normal(size=50)
    x = np.column_stack([np.ones(50), target, day] + [day * (groups == g) for g in range(4)])
    y = rng.normal(size=50)
    out = inference.jackknife_map(x, 1, groups)
    for g in range(5):
        keep = groups != g
        assert out[g] @ y == pytest.approx(np.linalg.lstsq(x[keep], y[keep], rcond=None)[0][1])
    with pytest.raises(ValueError):
        inference.estimable_weights(np.column_stack([np.ones(50), target, 2 * target]), 1)


def test_add_identified_drops_only_dependent_columns():
    base = np.column_stack([np.ones(20), np.arange(20.0)])
    x, kept, absorbed = inference.add_identified(base, {"twice": 2 * base[:, 1], "square": base[:, 1] ** 2})
    assert kept == ["square"] and absorbed == ["twice"] and x.shape == (20, 3)
