import ast
import io
import socket
import tokenize

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import integrate, stats

from componergy.daily import config
from componergy.daily.indices import aggregate, dryness, heat, reservoir, scdhi
from scripts.daily import run_indices

SOURCES = [config.REPO_ROOT / "src" / "componergy" / "daily" / "indices" / f"{n}.py" for n in ("aggregate", "heat", "dryness", "scdhi", "reservoir")]
SOURCES.append(config.REPO_ROOT / "scripts" / "daily" / "run_indices.py")
NETWORK = {"requests", "urllib", "urllib3", "http", "httpx", "socket", "ftplib", "aiohttp", "smtplib"}
OUTCOME_NAMES = ("caiso", "caiso_fuel", "eia930", "outcomes", "controls", "gasprice", "eia860")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network use in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture(scope="module")
def record():
    dates = aggregate.daily_dates("1951-01-01", "2025-12-31")
    return dates, aggregate.calendar_pools(dates), aggregate.calendar_targets(dates)


def test_extraterrestrial_radiation_fao56_example_8():
    day = pd.Timestamp("2023-09-03").dayofyear
    assert day == 246
    assert aggregate.extraterrestrial_radiation(-20.0, day) == pytest.approx(32.2, abs=0.1)


def test_hargreaves_pet_hand_computed():
    assert aggregate.hargreaves_pet(30.0, 10.0, 40.0) == pytest.approx(0.0023 * 16.32 * 37.8 * 20.0**0.5, rel=1e-12)
    assert aggregate.hargreaves_pet(30.0, 10.0, 40.0) == pytest.approx(6.34534, abs=1e-4)
    assert aggregate.hargreaves_pet(10.0, 12.0, 40.0) == 0.0


def test_pet_is_floored_at_zero():
    assert aggregate.unfloored_pet(-15.0, -35.0, 10.0) < 0
    assert aggregate.hargreaves_pet(-15.0, -35.0, 10.0) == 0.0
    field = np.array([[-15.0, 30.0]])
    maps = {name: np.array([0.5, 0.5]) for name in ("W_H", "W_D", "RW1", "RW2", "RW3")}
    _, pet, balance, floored = aggregate.aggregate_block(field, field - 20.0, np.ones((1, 2)), np.full((1, 2), 10.0), maps)
    assert floored == 1 and pet[0, 0] == 0.0 and pet[0, 1] > 0 and balance[0, 0] == 1.0


def test_same_day_pools_hold_one_value_per_year(record):
    dates, _, targets = record
    pools = aggregate.same_day_pools(dates)
    assert all(pool.size == 75 for pool in pools)
    assert set(dates[pools[58]].strftime("%m-%d")) == {"02-28"}
    assert set(dates[pools[59]].strftime("%m-%d")) == {"03-01"}
    assert dates.get_loc("1952-02-29") in targets[58]


def test_only_short_window_indices_drop_the_pooling(record):
    dates, pooled, targets = record
    same_day = aggregate.same_day_pools(dates)
    p = stats.gamma.rvs(2.0, scale=3.0, size=dates.size, random_state=18)
    wb = p - stats.gamma.rvs(4.0, scale=1.5, size=dates.size, random_state=19)
    columns, params, sums = dryness.dryness_indices(p, wb, pooled, same_day, targets)
    assert params["D3"]["n"].max() == 75 and params["D4"]["n"].max() == 75
    assert params["D3"]["n"][0] == 74 and params["D3"]["n"][200] == 75
    assert params["D1"]["n"].min() > 2000 and params["D2"]["n"].min() > 2000
    expected, _ = dryness.sapei(sums["D4"], same_day, targets)
    assert np.array_equal(columns["D4"], -expected, equal_nan=True)
    leap = dates.get_loc("1952-02-29")
    day = dryness.loglogistic_cdf(sums["D4"][leap], params["D4"]["alpha"][58], params["D4"]["beta"][58], params["D4"]["gamma"][58])
    assert columns["D4"][leap] == -dryness.to_normal(day)


def test_thresholds_use_june_to_september():
    dates = aggregate.daily_dates("2001-01-01", "2002-12-31")
    month = np.asarray(dates.month)
    values = np.where(np.isin(month, config.SEASON_MONTHS), 100.0, 0.0) + np.arange(dates.size) / dates.size
    frame = pd.DataFrame({name: values for name in ("H1", "D1", "D5", "SCDHI")})
    season, every_day = run_indices.thresholds(frame, {"default": np.ones(dates.size, dtype=bool)}, month)
    assert min(season.values()) >= 100.0
    assert every_day["SCDHI_p10"] < 1.0


def test_calendar_day_and_29_february(record):
    days = pd.DatetimeIndex(["2024-02-28", "2024-02-29", "2024-03-01", "2023-03-01", "2024-12-31", "2023-12-31"])
    assert aggregate.calendar_day(days).tolist() == [59, 59, 60, 60, 365, 365]
    dates, pools, targets = record
    values = np.random.default_rng(1).normal(size=dates.size)
    score, params = aggregate.calendar_zscore(values, pools, targets)
    for stamp in ("1952-02-28", "1952-02-29"):
        at = dates.get_loc(stamp)
        assert score[at] == (values[at] - params["mean"][58]) / params["sd"][58]
    leap = dates.get_loc("1952-02-29")
    assert leap in targets[58] and leap in pools[58]


def test_pools_are_circular_baseline_only():
    dates = aggregate.daily_dates("1950-12-01", "2026-03-01")
    pool = dates[aggregate.calendar_pools(dates)[0]]
    assert pool.year.min() == 1951 and pool.year.max() == 2025
    assert set(pool.strftime("%m-%d")) == set(pd.date_range("2022-12-17", "2023-01-16").strftime("%m-%d"))


def test_sti_of_normal_series_is_standard_per_calendar_day(record):
    dates, pools, targets = record
    values = np.random.default_rng(2).normal(20.0, 4.0, dates.size)
    score, _ = aggregate.calendar_zscore(values, pools, targets)
    means = np.array([score[t].mean() for t in targets])
    spreads = np.array([score[t].std(ddof=1) for t in targets])
    assert np.abs(means).max() < 5 / np.sqrt(75)
    assert np.abs(spreads - 1).max() < 0.4
    assert abs(score.mean()) < 0.01 and abs(score.std() - 1) < 0.01


def test_heat_indices_toy(record):
    h1 = np.array([10.0, 20.0, 30.0, 40.0])
    h2 = np.array([0.0, 10.0, 20.0, 30.0])
    assert heat.cooling_degrees(h1, h2, 18.3) == pytest.approx([0.0, 0.0, 6.7, 16.7])
    assert heat.cooling_degrees(h1, h2, 19.4) == pytest.approx([0.0, 0.0, 5.6, 15.6])
    out = heat.three_day_mean(h1)
    assert np.isnan(out[:2]).all() and out[2:].tolist() == [20.0, 30.0]


def test_trailing_sums_are_exact():
    values = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 5.0, 7.0])
    out = dryness.trailing_sum(values, 3)
    assert np.isnan(out[:2]).all()
    assert out[2:].tolist() == [3.0, 2.0, 0.0, 5.0, 12.0]
    noisy = np.concatenate([np.random.default_rng(3).random(1000) * 40, np.zeros(100)])
    assert dryness.trailing_sum(noisy, 90)[-1] == 0.0
    two = dryness.trailing_sum(np.column_stack([values, values * 2]), 3)
    assert np.array_equal(two[2:, 1], 2 * out[2:])
    with pytest.raises(ValueError):
        dryness.trailing_sum(np.array([1.0, np.nan]), 2)


def test_storage_lags_are_exact():
    dates = pd.date_range("2025-12-28", "2026-01-04")
    storage = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.date_range("2025-12-28", "2025-12-31"))
    first = reservoir.lagged(storage, dates, 1)
    second = reservoir.lagged(storage, dates, 2)
    assert np.array_equal(first, [np.nan, 1, 2, 3, 4, np.nan, np.nan, np.nan], equal_nan=True)
    assert np.array_equal(second, [np.nan, np.nan, 1, 2, 3, 4, np.nan, np.nan], equal_nan=True)


def test_storage_past_the_lock_date_is_refused(tmp_path):
    path = tmp_path / "total.csv"
    path.write_text("date,total_af\n2025-12-31,1\n2026-01-01,2\n")
    with pytest.raises(ValueError):
        reservoir.load_total_af(path)


def test_gamma_fit_matches_scipy():
    sample = stats.gamma.rvs(2.5, scale=40.0, size=3000, random_state=4)
    shape, scale = dryness.fit_gamma(np.concatenate([sample, np.zeros(100)])[:, None])
    reference = stats.gamma.fit(sample, floc=0)
    assert shape[0] == pytest.approx(reference[0], rel=1e-4)
    assert scale[0] == pytest.approx(reference[2], rel=1e-4)


def test_spi_of_gamma_series_is_standard_normal(record):
    dates, pools, targets = record
    values = stats.gamma.rvs(2.0, scale=30.0, size=dates.size, random_state=5)
    index, params = dryness.spi(values, pools, targets)
    assert abs(index.mean()) < 0.02 and abs(index.std() - 1) < 0.02
    assert np.quantile(index, [0.1, 0.5, 0.9]) == pytest.approx(stats.norm.ppf([0.1, 0.5, 0.9]), abs=0.04)
    assert (params["q"] == 0).all()
    same_day = targets[100]
    order = np.argsort(values[same_day])
    assert (np.diff(index[same_day][order]) >= 0).all()


def test_spi_zero_mass_rule(record):
    dates, pools, targets = record
    rng = np.random.default_rng(6)
    values = stats.gamma.rvs(2.0, scale=10.0, size=dates.size, random_state=7)
    values[rng.random(dates.size) < 0.3] = 0.0
    index, params = dryness.spi(values, pools, targets)
    day = 200
    n0, n = params["n0"][day], params["n"][day]
    assert n0 == (values[pools[day]] == 0).sum() and n == pools[day].size
    zero_target = targets[day][values[targets[day]] == 0][0]
    assert index[zero_target] == pytest.approx(stats.norm.ppf((n0 + 1) / (2 * (n + 1))), abs=1e-12)
    positive_target = targets[day][values[targets[day]] > 0][0]
    q = n0 / n
    expected = q + (1 - q) * stats.gamma.cdf(values[positive_target], params["shape"][day], scale=params["scale"][day])
    assert index[positive_target] == pytest.approx(stats.norm.ppf(expected), abs=1e-10)
    assert index[zero_target] < index[positive_target] or expected < q


def test_loglogistic_lmoments_recover_parameters():
    alpha, beta, gamma = 120.0, 5.0, -300.0
    sample = gamma + stats.fisk.rvs(beta, scale=alpha, size=200000, random_state=8)
    fitted = dryness.fit_loglogistic(sample[:, None])
    assert fitted[0][0] == pytest.approx(alpha, rel=0.03)
    assert fitted[1][0] == pytest.approx(beta, rel=0.03)
    assert fitted[2][0] == pytest.approx(gamma, abs=5.0)
    x = np.array([-400.0, -200.0, -150.0, 0.0])
    assert dryness.loglogistic_cdf(x, alpha, beta, gamma) == pytest.approx(stats.fisk.cdf(x - gamma, beta, scale=alpha), abs=1e-12)
    mirrored = [p[0] for p in dryness.fit_loglogistic(-sample[:, None])]
    assert mirrored[1] < 0
    original = dryness.loglogistic_cdf(x, fitted[0][0], fitted[1][0], fitted[2][0])
    assert dryness.loglogistic_cdf(-x, *mirrored) == pytest.approx(1 - original, abs=1e-9)


def test_sapei_of_loglogistic_series_is_standard_normal(record):
    dates, pools, targets = record
    values = -500.0 + stats.fisk.rvs(6.0, scale=300.0, size=dates.size, random_state=9)
    index, params = dryness.sapei(values, pools, targets)
    assert abs(index.mean()) < 0.02 and abs(index.std() - 1) < 0.03
    assert params["alpha"].shape == (365,)


def test_two_dimensional_fits_match_one_dimensional(record):
    dates, pools, targets = record
    values = stats.gamma.rvs(3.0, scale=5.0, size=(dates.size, 3), random_state=10)
    for function in (dryness.spi, dryness.sapei):
        together, _ = function(values, pools, targets)
        alone, _ = function(values[:, 1], pools, targets)
        assert together[:, 1] == pytest.approx(alone, abs=1e-10)


def draw_gaussian(rho, size, seed):
    z = np.random.default_rng(seed).multivariate_normal([0, 0], [[1, rho], [rho, 1]], size)
    return stats.norm.cdf(z[:, 0]), stats.norm.cdf(z[:, 1])


def draw_frank(theta, size, seed):
    rng = np.random.default_rng(seed)
    u, w = rng.random(size), rng.random(size)
    v = -np.log1p(w * np.expm1(-theta) / (w + (1 - w) * np.exp(-theta * u))) / theta
    return u, v


def test_copula_selects_gaussian():
    fits = scdhi.fit_copulas(*draw_gaussian(0.6, 8000, 11))
    assert scdhi.select_family(fits) == "gaussian"
    assert fits["gaussian"]["params"]["rho"] == pytest.approx(0.6, abs=0.05)


def test_copula_selects_frank():
    fits = scdhi.fit_copulas(*draw_frank(-6.0, 8000, 12))
    assert scdhi.select_family(fits) == "frank"
    assert fits["frank"]["params"]["theta"] == pytest.approx(-6.0, abs=0.4)


@pytest.mark.parametrize("rho", [-0.7, 0.0, 0.4])
def test_elliptical_orthant_probability(rho):
    half = np.array([0.5])
    expected = 0.25 - np.arcsin(rho) / (2 * np.pi)
    assert scdhi.hot_dry_probability("gaussian", {"rho": rho}, half, half)[0] == pytest.approx(expected, abs=1e-12)
    assert scdhi.hot_dry_probability("student_t", {"rho": rho, "nu": 4.0}, half, half)[0] == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("u,v", [(0.9, 0.1), (0.5, 0.8), (0.05, 0.02), (0.99, 0.5)])
def test_hot_dry_probability_against_quadrature(u, v):
    rho, nu = -0.5, 3.0
    x0, y0 = stats.t.ppf(u, nu), stats.t.ppf(v, nu)

    def density(x):
        scale = np.sqrt((nu + x**2) * (1 - rho**2) / (nu + 1))
        return stats.t.pdf(x, nu) * stats.t.cdf((y0 - rho * x) / scale, nu + 1)

    expected = integrate.quad(density, x0, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
    got = scdhi.hot_dry_probability("student_t", {"rho": rho, "nu": nu}, np.array([u]), np.array([v]))[0]
    assert got == pytest.approx(expected, abs=1e-6)
    normal = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]])
    expected = v - normal.cdf([stats.norm.ppf(u), stats.norm.ppf(v)])
    got = scdhi.hot_dry_probability("gaussian", {"rho": rho}, np.array([u]), np.array([v]))[0]
    assert got == pytest.approx(expected, abs=1e-8)


def test_frank_and_rotated_gumbel_joint_probability():
    u, v = np.array([0.9, 0.3]), np.array([0.1, 0.7])
    theta = -4.0
    c = -np.log1p(np.expm1(-theta * u) * np.expm1(-theta * v) / np.expm1(-theta)) / theta
    assert scdhi.hot_dry_probability("frank", {"theta": theta}, u, v) == pytest.approx(v - c)
    assert scdhi.hot_dry_probability("rotated_gumbel", {"theta": 1.0}, u, v) == pytest.approx((1 - u) * v)
    strong = scdhi.hot_dry_probability("rotated_gumbel", {"theta": 3.0}, u, v)
    assert (strong > (1 - u) * v).all() and (strong <= np.minimum(1 - u, v) + 1e-12).all()


def test_gringorten_reference_and_interpolation():
    values, positions = scdhi.gringorten_reference(np.array([0.3, 0.1, 0.2]))
    assert values.tolist() == [0.1, 0.2, 0.3]
    assert positions == pytest.approx((np.arange(1, 4) - 0.44) / 3.12)


def test_scdhi_day_lower_when_hot_and_dry():
    u, v = draw_gaussian(-0.4, 2000, 13)
    index, record = scdhi.calendar_day_scdhi(u, v, np.array([0.99, 0.01, np.nan]), np.array([0.01, 0.99, 0.5]))
    assert index[0] < index[1] and np.isnan(index[2])
    assert record["n"] == 2000 and record["family"] in scdhi.FAMILIES


def toy_grid():
    lat = np.array([34.0, 34.1, 34.2])
    lon = np.array([-120.0, -119.9, -119.8, -119.7])
    land = np.ones((3, 4), dtype=bool)
    land[0, 0] = False
    rng = np.random.default_rng(14)
    maps = {}
    for name in ("W_H", "W_D", "RW1", "RW2", "RW3"):
        w = np.where(land, rng.random(land.shape), 0.0)
        if name == "W_D":
            w[2] = 0.0
        maps[name] = w / w.sum()
    return lat, lon, land, maps


def test_month_by_month_aggregation_equals_one_shot(tmp_path):
    lat, lon, land, maps = toy_grid()
    dates = aggregate.daily_dates("2024-01-01", "2024-03-31")
    rng = np.random.default_rng(15)
    tmin = np.where(land, rng.uniform(0, 15, (dates.size, 3, 4)), np.nan)
    fields = {"tmin": tmin, "tmax": tmin + rng.uniform(-1, 20, tmin.shape), "prcp": np.where(land, rng.uniform(0, 9, tmin.shape), np.nan)}
    units = {"tmin": "degree_Celsius", "tmax": "degree_Celsius", "prcp": "millimeter"}

    def open_month(year, month, name):
        pick = (dates.year == year) & (dates.month == month)
        return xr.DataArray(fields[name][pick], dims=("time", "lat", "lon"), coords={"time": dates[pick], "lat": lat, "lon": lon}, attrs={"units": units[name]})

    n_dry = int((maps["W_D"] > 0).sum())
    store = aggregate.CellStore(tmp_path, n_dry, chunk=3)
    index, frames, found = aggregate.aggregate_record(aggregate.month_list(dates), open_month, land, lat, maps, store)
    assert index.equals(dates)
    ra = aggregate.extraterrestrial_radiation(lat[None, :, None], np.asarray(dates.dayofyear)[:, None, None])
    pet = aggregate.hargreaves_pet(fields["tmax"], fields["tmin"], ra)
    balance = fields["prcp"] - pet
    one_shot = {
        ("primary", "H1"): np.nansum(fields["tmax"] * maps["W_H"], axis=(1, 2)),
        ("primary", "H2"): np.nansum(fields["tmin"] * maps["W_H"], axis=(1, 2)),
        ("primary", "P_D"): np.nansum(fields["prcp"] * maps["W_D"], axis=(1, 2)),
        ("primary", "WB_D"): np.nansum(balance * maps["W_D"], axis=(1, 2)),
        ("RW1", "WB_D"): np.nansum(balance * maps["RW1"], axis=(1, 2)),
        ("RW3", "H1"): np.nansum(fields["tmax"] * maps["RW3"], axis=(1, 2)),
    }
    for (label, name), expected in one_shot.items():
        assert np.abs(frames[label][name] - expected).max() <= 1e-12
    assert set(frames["RW3"]) == {"H1", "H2"}
    assert found["n_tmax_below_tmin"] == int((fields["tmax"][:, land] < fields["tmin"][:, land]).sum())
    assert found["n_cell_days"] == dates.size * land.sum()
    stored = np.concatenate([aggregate.read_cells(store.path("wb", i), store.width(i)) for i in range(len(store.slices))], axis=1)
    assert np.array_equal(stored, balance[:, maps["W_D"] > 0])


def test_cell_chunk_is_the_weighted_mean_of_cell_indices(tmp_path):
    dates = aggregate.daily_dates("1951-01-01", "1975-12-31")
    p = stats.gamma.rvs(0.8, scale=3.0, size=(dates.size, 2), random_state=16)
    wb = p - stats.gamma.rvs(4.0, scale=1.0, size=p.shape, random_state=17)
    store = aggregate.CellStore(tmp_path, 2)
    store.append("p", p)
    store.append("wb", wb)
    weights = np.array([0.25, 0.75])
    sums, counts = dryness.standardize_cell_chunk(store.path("p", 0), store.path("wb", 0), weights, dates)
    pooled, same_day, targets = aggregate.calendar_pools(dates), aggregate.same_day_pools(dates), aggregate.calendar_targets(dates)
    for name, (source, window, kind) in dryness.INDEX_SOURCES.items():
        pools = dryness.window_pools(window, pooled, same_day)
        series = p if source == "P_D" else wb
        cells = [-dryness.standardize(dryness.trailing_sum(series[:, i], window), kind, pools, targets)[0] for i in range(2)]
        expected = 0.25 * cells[0] + 0.75 * cells[1]
        assert np.array_equal(np.isnan(sums[name]), np.isnan(expected))
        assert np.nanmax(np.abs(sums[name] - expected)) < 1e-9
        assert counts[f"{name}_cell_days_unfitted"] == 0


def test_no_comments_docstrings_network_or_outcome_imports():
    for path in SOURCES + [config.REPO_ROOT / "tests" / "daily" / "test_indices.py"]:
        text = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], path
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, path
        if path not in SOURCES:
            continue
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names += [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
        assert not {n.split(".")[0] for n in names} & NETWORK, path
        assert not [n for n in names if n.split(".")[-1] in (*OUTCOME_NAMES, "fetch")], path
