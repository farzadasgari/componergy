import datetime as dt

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from scripts.daily import verify_s2 as v


def test_ra_fao56_example_8():
    doy = dt.date(2001, 9, 3).timetuple().tm_yday
    assert doy == 246
    assert v.ra_numeric(-20.0, doy)[0, 0] == pytest.approx(32.2, abs=0.05)


def test_ra_numeric_converges_with_step():
    fine = v.ra_numeric(38.0, 172, step_minutes=0.25)[0, 0]
    assert v.ra_numeric(38.0, 172, step_minutes=5.0)[0, 0] == pytest.approx(fine, abs=2e-3)


def test_pet_is_floored_and_known():
    ra = 40.0
    expected = 0.0023 * 0.408 * ra * (25.0 + 17.8) * np.sqrt(10.0)
    assert v.hargreaves_pet(ra, 30.0, 20.0) == pytest.approx(expected)
    assert v.hargreaves_pet(ra, -30.0, -40.0) == 0.0


def test_weighted_mean():
    cube = np.array([[[1.0, 3.0], [np.nan, 5.0]]])
    weights = np.array([[1.0, 1.0], [0.0, 2.0]])
    assert v.weighted_mean(cube, weights)[0] == pytest.approx(3.5)


def test_pool_wraps_the_year_and_keeps_leap_days():
    dates = pd.date_range("1951-01-01", "2025-12-31")
    assert v.pool_mask(dates, 7, 1, 1951, 2025, 15).sum() == 75 * 31
    assert v.pool_mask(dates, 1, 1, 1951, 2025, 15).sum() == 75 * 31
    assert dates[v.pool_mask(dates, 3, 1, 1951, 2025, 15)].isin([pd.Timestamp("2024-02-29")]).any()


def test_calendar_index_maps_leap_day_to_28_february():
    index = v.calendar_index(pd.DatetimeIndex(["2024-02-28", "2024-02-29", "2024-03-01"]))
    assert index.tolist() == [58, 58, 59]


def test_gamma_mle_matches_scipy():
    x = np.random.default_rng(1).gamma(3.0, 5.0, 4000)
    shape, scale = v.gamma_mle(x)
    ref_shape, _, ref_scale = stats.gamma.fit(x, floc=0)
    assert shape == pytest.approx(ref_shape, rel=1e-6)
    assert scale == pytest.approx(ref_scale, rel=1e-6)


def test_gamma_spi_zero_sum_position():
    sample = np.concatenate([np.zeros(3), np.arange(1.0, 8.0)])
    out = v.gamma_spi(sample, np.array([0.0]))
    assert out[0] == pytest.approx(special.ndtri(4.0 / 22.0))


def test_lmoments_direct_weights_match_enumeration():
    x = np.random.default_rng(2).gumbel(size=40)
    assert v.lmoments_order(x) == pytest.approx(v.lmoments_brute(x), rel=1e-12)


def test_lmoments_of_equally_spaced_sample():
    l1, l2, l3 = v.lmoments_order(np.array([1.0, 2.0, 3.0]))
    assert (l1, l2, l3) == pytest.approx((2.0, 2.0 / 3.0, 0.0))


def test_glo_recovers_logistic():
    x = stats.logistic.rvs(loc=2.0, scale=3.0, size=200000, random_state=3)
    xi, alpha, k = v.glo_params(*v.lmoments_order(x))
    assert (xi, alpha) == pytest.approx((2.0, 3.0), rel=0.02)
    assert abs(k) < 0.01
    assert v.glo_cdf(np.array([2.0]), 2.0, 3.0, 0.0)[0] == pytest.approx(0.5)


def test_glo_matches_three_parameter_log_logistic():
    alpha, beta, gamma = 10.0, 5.0, -3.0
    u = (np.arange(200000) + 0.5) / 200000
    x = gamma + alpha * (u / (1 - u)) ** (1 / beta)
    fitted = v.glo_params(*v.lmoments_order(x))
    points = np.array([2.0, 7.0, 15.0])
    truth = 1 / (1 + (alpha / (points - gamma)) ** beta)
    assert v.glo_cdf(points, *fitted) == pytest.approx(truth, abs=2e-3)


@pytest.mark.parametrize("family,theta", [("gaussian", [0.6]), ("student_t", [0.6, 5.0])])
def test_elliptical_cdf_at_the_median(family, theta):
    got = v.copula_cdf(family, theta, np.array([0.5]), np.array([0.5]))[0]
    assert got == pytest.approx(0.25 + np.arcsin(0.6) / (2 * np.pi), abs=1e-6)


@pytest.mark.parametrize(
    "family,theta",
    [("gaussian", [-0.5]), ("frank", [3.0]), ("frank", [-3.0]), ("student_t", [0.4, 6.0]), ("rotated_gumbel", [1.7])],
)
def test_density_integrates_to_cdf(family, theta):
    nodes, weights = np.polynomial.legendre.leggauss(200)
    z = (nodes + 1) / 2
    w = weights / 2
    a, b = 0.6, 0.7
    u, q = np.meshgrid(a * z, b * z, indexing="ij")
    density = np.exp(v.loglik_terms(family, theta, u, q))
    mass = np.sum(density * np.outer(a * w, b * w))
    assert v.copula_cdf(family, theta, np.array([a]), np.array([b]))[0] == pytest.approx(mass, abs=2e-3)


def test_independent_gumbel_and_joint_probability():
    u, q = np.array([0.3]), np.array([0.8])
    assert v.copula_cdf("rotated_gumbel", [1.0], u, q)[0] == pytest.approx(0.24)
    assert v.joint_probability("rotated_gumbel", [1.0], u, q)[0] == pytest.approx(0.8 - 0.24)


def test_fit_recovers_gaussian_correlation():
    z = np.random.default_rng(4).multivariate_normal([0, 0], [[1, -0.4], [-0.4, 1]], 5000)
    theta, _ = v.fit_family("gaussian", special.ndtr(z[:, 0]), special.ndtr(z[:, 1]))
    assert theta[0] == pytest.approx(-0.4, abs=0.03)


def test_gringorten():
    got = v.gringorten_normal(np.array([3.0, 1.0, 2.0]), np.array([1.0, 3.0, 0.0]))
    assert got == pytest.approx(special.ndtri(np.array([0.56, 2.56, 0.56]) / 3.12))


def test_compare_flags_missing_mismatch():
    index = pd.date_range("2000-01-01", periods=3)
    result = v.compare(pd.Series([1.0, np.nan, 3.0], index=index), pd.Series([1.0, 2.0, 3.0], index=index), 1e-6)
    assert result["status"] == "FAIL"
    assert result["missing_mismatch_days"] == 1


def test_day_file_drops_the_trailing_midnight_row(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("Time,Current demand\n00:00,10\n00:05,20\n01:00,30\n00:00,999\n")
    out = v.read_day_file(path)
    assert out.loc[0, "current demand"] == 15
    assert out.loc[1, "current demand"] == 30


def test_evening_mean_needs_all_five_hours():
    index = pd.date_range("2020-07-01 17:00", periods=5, freq="h").append(
        pd.date_range("2020-07-02 17:00", periods=4, freq="h")
    )
    out = v.evening_mean(pd.Series(np.arange(9.0), index=index))
    assert out.iloc[0] == 2.0
    assert np.isnan(out.iloc[1])


def test_shift_correlations_find_the_lag():
    rng = np.random.default_rng(5)
    base = pd.Series(rng.normal(size=500).cumsum())
    result = v.shift_correlations(base, base.shift(1), np.ones(500, dtype=bool))
    assert max(result, key=lambda k: result[k][0]) == 1


def test_california_holidays_2023():
    days = v.california_holidays(2023)
    for expected in ("2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-09-04", "2023-11-23", "2023-11-24"):
        assert dt.date.fromisoformat(expected) in days


def test_carry_forward():
    prices = np.array(["2020-01-02", "2020-01-10"], dtype="datetime64[D]")
    dates = np.array(["2020-01-02", "2020-01-07", "2020-01-10"], dtype="datetime64[D]")
    value, carried = v.carry_forward(dates, prices, np.array([1.0, 2.0]))
    assert value.tolist() == [1.0, 1.0, 2.0]
    assert carried.tolist() == [0, 5, 0]


def test_slot_pool_counts_leap_days_as_extra():
    dates = pd.date_range("1951-01-01", "2025-12-31")
    slots = v.calendar_index(dates)
    assert v.slot_pool_mask(dates, slots, 58, 1951, 2025, 15).sum() == 75 * 31 + 19
    assert v.slot_pool_mask(dates, slots, 200, 1951, 2025, 15).sum() == 75 * 31
