import datetime as dt
import itertools
import json
import resource

import numpy as np
import pandas as pd
import xarray as xr
import xlrd
from scipy import optimize, special, stats

from componergy.daily import config
from componergy.daily.data.climate_source import source_for

SEED = 7
JJAS = (6, 7, 8, 9)
LAST_OUTCOME_DATE = pd.Timestamp("2025-12-31")
TZ = "America/Los_Angeles"
EVENING = (17, 18, 19, 20, 21)
SUPPLY = ["solar", "wind", "geothermal", "biomass", "biogas", "small hydro", "large hydro", "nuclear", "other"]
ALL_SUPPLY = SUPPLY + ["coal", "natural gas", "batteries", "imports"]
FAMILIES = ("gaussian", "frank", "student_t", "rotated_gumbel")
GL_NODES, GL_WEIGHTS = np.polynomial.legendre.leggauss(160)
GL_Z = 0.5 * (GL_NODES + 1.0)
GL_W = 0.5 * GL_WEIGHTS


def ra_numeric(lat_deg, doy, step_minutes=1.0):
    doy = np.atleast_1d(np.asarray(doy, dtype="float64"))
    lat = np.atleast_1d(np.radians(np.asarray(lat_deg, dtype="float64")))
    decl = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    inv_dist = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    n_steps = int(round(1440.0 / step_minutes))
    minutes = (np.arange(n_steps) + 0.5) * step_minutes
    hour_angle = 2.0 * np.pi * (minutes - 720.0) / 1440.0
    cos_h = np.cos(hour_angle)
    out = np.empty((doy.size, lat.size))
    for i in range(doy.size):
        a = np.sin(lat) * np.sin(decl[i])
        b = np.cos(lat) * np.cos(decl[i])
        elevation_sine = a[:, None] + b[:, None] * cos_h[None, :]
        out[i] = 0.0820 * inv_dist[i] * np.clip(elevation_sine, 0.0, None).sum(axis=1) * step_minutes
    return out


def hargreaves_pet(ra_mj, tmax, tmin):
    tmean = 0.5 * (tmax + tmin)
    pet = 0.0023 * 0.408 * ra_mj * (tmean + 17.8) * np.sqrt(np.maximum(tmax - tmin, 0.0))
    return np.maximum(pet, 0.0)


def weighted_mean(cube, weights):
    use = weights > 0
    values = cube[:, use]
    if not np.isfinite(values).all():
        raise ValueError("missing value on a weighted cell")
    w = weights[use]
    return values @ w / w.sum()


def calendar_keys():
    base = dt.date(2001, 1, 1)
    return [((base + dt.timedelta(i)).month, (base + dt.timedelta(i)).day) for i in range(365)]


def calendar_index(dates):
    lookup = {key: i for i, key in enumerate(calendar_keys())}
    lookup[(2, 29)] = lookup[(2, 28)]
    return np.array([lookup[(d.month, d.day)] for d in dates])


def pool_mask(dates, month, day, first_year, last_year, half_width):
    in_base = (dates.year >= first_year) & (dates.year <= last_year)
    ordinal = dates.values.astype("datetime64[D]").astype("int64")
    hit = np.zeros(len(dates), dtype=bool)
    for year in range(first_year - 1, last_year + 2):
        anchor = np.datetime64(dt.date(year, month, day), "D").astype("int64")
        hit |= np.abs(ordinal - anchor) <= half_width
    return hit & in_base


def slot_pool_mask(dates, slots, target_slot, first_year, last_year, half_width):
    distance = np.abs(slots - target_slot)
    distance = np.minimum(distance, 365 - distance)
    return (distance <= half_width) & (dates.year >= first_year) & (dates.year <= last_year)


def exact_day_mask(dates, month, day, first_year, last_year):
    return (dates.year >= first_year) & (dates.year <= last_year) & (dates.month == month) & (dates.day == day)


def gamma_mle(x):
    mean = x.mean()
    s = np.log(mean) - np.log(x).mean()
    shape = optimize.brentq(lambda k: np.log(k) - special.digamma(k) - s, 1e-3, 1e7, xtol=1e-12, rtol=1e-14)
    return shape, mean / shape


def gamma_spi(sample, targets):
    sample = sample[np.isfinite(sample)]
    n = sample.size
    positive = sample[sample > 0]
    n0 = n - positive.size
    shape, scale = gamma_mle(positive)
    q = n0 / n
    prob = q + (1.0 - q) * special.gammainc(shape, np.maximum(targets, 0.0) / scale)
    prob = np.where(targets <= 0, (n0 + 1.0) / (2.0 * (n + 1.0)), prob)
    prob = np.where(np.isfinite(targets), prob, np.nan)
    return special.ndtri(prob)


def lmoments_order(sample):
    x = np.sort(sample)
    n = x.size
    r = np.arange(1, n + 1, dtype="float64")
    below1 = r - 1
    above1 = n - r
    below2 = below1 * (below1 - 1) / 2
    above2 = above1 * (above1 - 1) / 2
    c2 = n * (n - 1) / 2
    c3 = n * (n - 1) * (n - 2) / 6
    l1 = x.mean()
    l2 = np.sum((below1 - above1) * x) / (2 * c2)
    l3 = np.sum((below2 - 2 * below1 * above1 + above2) * x) / (3 * c3)
    return l1, l2, l3


def triple_index(n):
    return np.array(list(itertools.combinations(range(n), 3)), dtype=np.int64).T


def lmoments_brute(sample, triples=None):
    x = np.sort(sample)
    n = x.size
    i, j = np.triu_indices(n, 1)
    l2 = 0.5 * np.mean(x[j] - x[i])
    a, b, c = triple_index(n) if triples is None else triples
    l3 = np.mean(x[c] - 2 * x[b] + x[a]) / 3.0
    return x.mean(), l2, l3


def glo_params(l1, l2, l3):
    k = -l3 / l2
    if abs(k) < 1e-10:
        return l1, l2, 0.0
    alpha = l2 * np.sin(k * np.pi) / (k * np.pi)
    xi = l1 - alpha * (1.0 / k - np.pi / np.sin(k * np.pi))
    return xi, alpha, k


def glo_cdf(x, xi, alpha, k):
    z = (x - xi) / alpha
    if k == 0.0:
        return special.expit(z)
    inside = 1.0 - k * z
    with np.errstate(invalid="ignore", divide="ignore"):
        y = -np.log(inside) / k
    out = special.expit(y)
    out = np.where(inside <= 0, 1.0 if k > 0 else 0.0, out)
    return np.where(np.isfinite(x), out, np.nan)


def loglik_terms(family, theta, u, v):
    if family == "gaussian":
        rho = theta[0]
        a, b = special.ndtri(u), special.ndtri(v)
        one = 1 - rho * rho
        return -0.5 * np.log(one) - (rho * rho * (a * a + b * b) - 2 * rho * a * b) / (2 * one)
    if family == "frank":
        t = theta[0]
        if abs(t) < 1e-8:
            return np.zeros_like(u)
        big = -np.expm1(-t)
        denom = big - np.expm1(-t * u) * np.expm1(-t * v)
        return np.log(t * big) - t * (u + v) - 2 * np.log(np.abs(denom))
    if family == "student_t":
        rho, nu = theta
        a, b = special.stdtrit(nu, u), special.stdtrit(nu, v)
        one = 1 - rho * rho
        quad = (a * a - 2 * rho * a * b + b * b) / (nu * one)
        joint = (
            special.gammaln((nu + 2) / 2)
            - special.gammaln(nu / 2)
            - np.log(nu * np.pi)
            - 0.5 * np.log(one)
            - (nu + 2) / 2 * np.log1p(quad)
        )
        const = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
        margins = 2 * const - (nu + 1) / 2 * (np.log1p(a * a / nu) + np.log1p(b * b / nu))
        return joint - margins
    t = theta[0]
    w = 1 - v
    x, y = -np.log(u), -np.log(w)
    big = x**t + y**t
    root = big ** (1 / t)
    return -root + x + y + (t - 1) * (np.log(x) + np.log(y)) + (2 / t - 2) * np.log(big) + np.log1p((t - 1) / root)


def fit_family(family, u, v):
    u = np.clip(u, 1e-12, 1 - 1e-12)
    v = np.clip(v, 1e-12, 1 - 1e-12)

    def nll(theta):
        return -np.sum(loglik_terms(family, theta, u, v))

    if family == "student_t":
        best = None
        for start in ((0.0, 8.0), (-0.3, 30.0)):
            res = optimize.minimize(
                nll,
                start,
                method="Nelder-Mead",
                bounds=((-0.99, 0.99), (2.01, 200.0)),
                options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000},
            )
            if best is None or res.fun < best.fun:
                best = res
        return best.x, 2 * 2 + 2 * best.fun
    bounds = {"gaussian": (-0.99, 0.99), "frank": (-50.0, 50.0), "rotated_gumbel": (1.0, 30.0)}[family]
    res = optimize.minimize_scalar(lambda t: nll([t]), bounds=bounds, method="bounded", options={"xatol": 1e-9})
    theta, value = [res.x], res.fun
    if family == "rotated_gumbel" and nll([1.0]) < value:
        theta, value = [1.0], nll([1.0])
    return np.array(theta), 2 + 2 * value


def copula_cdf(family, theta, u, v):
    u = np.clip(np.asarray(u, dtype="float64"), 1e-12, 1 - 1e-12)
    v = np.clip(np.asarray(v, dtype="float64"), 1e-12, 1 - 1e-12)
    if family == "frank":
        t = theta[0]
        if abs(t) < 1e-8:
            return u * v
        return -np.log1p(np.expm1(-t * u) * np.expm1(-t * v) / np.expm1(-t)) / t
    if family == "rotated_gumbel":
        t = theta[0]
        w = 1 - v
        inner = np.exp(-(((-np.log(u)) ** t + (-np.log(w)) ** t) ** (1 / t)))
        return u - inner
    s = u[:, None] * GL_Z[None, :] ** 3
    jac = u[:, None] * 3 * GL_Z[None, :] ** 2 * GL_W[None, :]
    if family == "gaussian":
        rho = theta[0]
        x = special.ndtri(s)
        cond = special.ndtr((special.ndtri(v)[:, None] - rho * x) / np.sqrt(1 - rho * rho))
    else:
        rho, nu = theta
        x = special.stdtrit(nu, s)
        scale = np.sqrt((nu + x * x) * (1 - rho * rho) / (nu + 1))
        cond = special.stdtr(nu + 1, (special.stdtrit(nu, v)[:, None] - rho * x) / scale)
    return np.sum(cond * jac, axis=1)


def joint_probability(family, theta, u, v):
    if family == "rotated_gumbel":
        return v - copula_cdf(family, theta, u, v)
    return v - copula_cdf(family, theta, u, v)


def gringorten_normal(pool_values, targets):
    ordered = np.sort(pool_values)
    n = ordered.size
    rank = np.clip(np.searchsorted(ordered, targets, side="right"), 1, n)
    return special.ndtri((rank - 0.44) / (n + 0.12))


def compare(mine, saved, tol):
    mine, saved = mine.astype("float64").align(saved.astype("float64"), join="right")
    both = mine.notna() & saved.notna()
    missing = mine.notna() != saved.notna()
    with np.errstate(invalid="ignore"):
        diff = (mine[both] - saved[both]).abs()
    diff = diff.where(mine[both] != saved[both], 0.0)
    largest = float(diff.max()) if len(diff) else float("nan")
    out = {
        "n_compared": int(both.sum()),
        "max_abs_diff": largest,
        "date_of_max": str(diff.idxmax().date()) if len(diff) else None,
        "n_over_tolerance": int((diff > tol).sum()),
        "missing_mismatch_days": int(missing.sum()),
        "first_missing_mismatch": [str(d.date()) for d in missing[missing].index[:10]],
        "n_mine_only": int((mine.notna() & saved.isna()).sum()),
        "n_saved_only": int((saved.notna() & mine.isna()).sum()),
    }
    out["status"] = "PASS" if len(diff) and largest <= tol and out["missing_mismatch_days"] == 0 else "FAIL"
    return out


class Report:
    def __init__(self):
        self.rows = []
        self.detail = {}

    def add(self, check, item, statistic, tolerance, status):
        self.rows.append(
            {"check": check, "item": item, "statistic": statistic, "tolerance": tolerance, "status": status}
        )
        print(f"{check:3s} {item:44s} {statistic!s:24s} tol={tolerance!s:8s} {status}", flush=True)

    def series(self, check, item, mine, saved, tol):
        result = compare(mine, saved, tol)
        self.detail[f"{check}:{item}"] = result
        stat = f"{result['max_abs_diff']:.3e}"
        if result["missing_mismatch_days"]:
            stat += f" missing_mismatch={result['missing_mismatch_days']}"
        self.add(check, item, stat, tol, result["status"])
        return result

    def write(self):
        config.ensure_dirs()
        pd.DataFrame(self.rows).to_csv(config.OUT_TABLES / "s2_verification.csv", index=False)
        with open(config.OUT_LOGS / "s2_verification.json", "w") as handle:
            json.dump(self.detail, handle, indent=1, default=str)


def read_csv_dates(name):
    return pd.read_csv(config.DATA_PROCESSED / name, parse_dates=["date"], low_memory=False).set_index("date")


def read_month(year, month, lat, lon):
    path, label = source_for(year, month)
    with xr.open_dataset(path) as ds:
        if label == "current_raw":
            i = np.abs(ds["lat"].values[:, None] - lat[None, :]).argmin(axis=0)
            j = np.abs(ds["lon"].values[:, None] - lon[None, :]).argmin(axis=0)
            ds = ds.isel(lat=i, lon=j)
        if np.abs(ds["lat"].values - lat).max() > 1e-4 or np.abs(ds["lon"].values - lon).max() > 1e-4:
            raise ValueError(f"grid mismatch in {path}")
        times = pd.DatetimeIndex(ds["time"].values).normalize()
        cubes = {k: ds[k].transpose("time", "lat", "lon").values.astype("float64") for k in ("prcp", "tmax", "tmin")}
    expected = pd.date_range(f"{year}-{month:02d}-01", periods=pd.Period(f"{year}-{month:02d}").days_in_month)
    if not times.equals(expected):
        raise ValueError(f"time axis mismatch in {path}")
    return times, cubes, label


def check_v1(report, indices):
    all_months = [(p.year, p.month) for p in pd.period_range("1951-01", "2026-09", freq="M")]
    fixed = [(2023, 7), (2026, 5), (2026, 6), (2026, 7), (2026, 8), (2026, 9)]
    pool = [m for m in all_months if m not in fixed]
    rng = np.random.default_rng(SEED)
    chosen = sorted([pool[i] for i in rng.choice(len(pool), 60, replace=False)] + fixed)
    with xr.open_dataset(config.DATA_PROCESSED / "weights_ca.nc") as ds:
        lat, lon = ds["lat"].values.copy(), ds["lon"].values.copy()
        w_h = np.nan_to_num(ds["W_H"].transpose("lat", "lon").values)
        w_d = np.nan_to_num(ds["W_D"].transpose("lat", "lon").values)
    table = ra_numeric(lat.astype("float64"), np.arange(1, 367))
    pieces, labels = [], {}
    for year, month in chosen:
        times, cubes, label = read_month(year, month, lat, lon)
        labels[label] = labels.get(label, 0) + 1
        ra = table[times.dayofyear.values - 1][:, :, None]
        water = cubes["prcp"] - hargreaves_pet(ra, cubes["tmax"], cubes["tmin"])
        pieces.append(
            pd.DataFrame(
                {
                    "H1": weighted_mean(cubes["tmax"], w_h),
                    "H2": weighted_mean(cubes["tmin"], w_h),
                    "P_D": weighted_mean(cubes["prcp"], w_d),
                    "WB_D": weighted_mean(water, w_d),
                },
                index=times,
            )
        )
    mine = pd.concat(pieces)
    report.detail["V1:months"] = {"months": [f"{y}-{m:02d}" for y, m in chosen], "source_counts": labels}
    for name, tol in (("H1", 1e-6), ("H2", 1e-6), ("P_D", 1e-6), ("WB_D", 0.01)):
        report.series("V1", name, mine[name], indices[name].reindex(mine.index), tol)


def per_day_standardise(x, first_year, last_year, half_width=15):
    dates = x.index
    index = calendar_index(dates)
    values = x.values
    out = np.full(len(x), np.nan)
    for i, (month, day) in enumerate(calendar_keys()):
        sample = values[pool_mask(dates, month, day, first_year, last_year, half_width)]
        sample = sample[np.isfinite(sample)]
        target = index == i
        out[target] = (values[target] - sample.mean()) / sample.std(ddof=1)
    return pd.Series(out, index=dates)


def check_v2(report, indices):
    h1, h2 = indices["H1"], indices["H2"]
    mine = {
        "H3": np.maximum(0.0, (h1 + h2) / 2 - 18.3),
        "H3_194": np.maximum(0.0, (h1 + h2) / 2 - 19.4),
        "H4": (h1 + h1.shift(1) + h1.shift(2)) / 3,
        "H5": per_day_standardise(h1, 1951, 2025),
    }
    members = json.loads(config.CDEC_BASELINE_PATH.read_text())["members"]["total_af"]
    storage = read_csv_dates("cdec_storage_daily.csv")[members].sum(axis=1, min_count=len(members))
    full = pd.date_range(storage.index.min(), indices.index.max())
    storage = storage.reindex(full)
    for name, lag in (("D5", 1), ("D5_lag2", 2)):
        lagged = storage.shift(lag).reindex(indices.index)
        mine[name] = -per_day_standardise(lagged, 2001, 2025)
    for name, series in mine.items():
        report.series("V2", name, series, indices[name], 1e-6)
    return mine


def check_v3(report, indices):
    dates = indices.index
    index = calendar_index(dates)
    sums = {
        ("D1", 365): indices["P_D"].rolling(365, min_periods=365).apply(np.sum, raw=True),
        ("D2", 365): indices["WB_D"].rolling(365, min_periods=365).apply(np.sum, raw=True),
        ("D3", 90): indices["P_D"].rolling(90, min_periods=90).apply(np.sum, raw=True),
        ("D4", 90): indices["WB_D"].rolling(90, min_periods=90).apply(np.sum, raw=True),
    }
    values = {name: series.values for (name, _), series in sums.items()}
    out = {name: np.full(len(dates), np.nan) for name in values}
    triples = {}
    outside = {"D2": 0, "D4": 0}
    for i, (month, day) in enumerate(calendar_keys()):
        target = index == i
        pooled = pool_mask(dates, month, day, 1951, 2025, 15)
        exact = exact_day_mask(dates, month, day, 1951, 2025)
        out["D1"][target] = -gamma_spi(values["D1"][pooled], values["D1"][target])
        out["D3"][target] = -gamma_spi(values["D3"][exact], values["D3"][target])
        for name, mask in (("D2", pooled), ("D4", exact)):
            sample = values[name][mask]
            sample = sample[np.isfinite(sample)]
            if name == "D4":
                if sample.size not in triples:
                    triples[sample.size] = triple_index(sample.size)
                moments = lmoments_brute(sample, triples[sample.size])
            else:
                moments = lmoments_order(sample)
            prob = glo_cdf(values[name][target], *glo_params(*moments))
            outside[name] += int(np.sum((prob <= 0) | (prob >= 1)))
            out[name][target] = -special.ndtri(prob)
    mine = {name: pd.Series(v, index=dates) for name, v in out.items()}
    report.detail["V3:targets_outside_fitted_support"] = outside
    for name, series in mine.items():
        report.series("V3", name, series, indices[name], 1e-3)
    return mine


def check_v4(report, indices, h5, d2, params):
    dates = indices.index
    index = calendar_index(dates)
    rng = np.random.default_rng(SEED)
    days = sorted(int(i) for i in rng.choice(365, 24, replace=False))
    u_all = special.ndtr(h5.values)
    v_all = special.ndtr(-d2.values)
    saved_family = params["series"]["primary"]["SCDHI"]["family"]
    saved_aic = params["series"]["primary"]["SCDHI"]["aic"]
    mine = pd.Series(np.nan, index=dates)
    fits = {}
    for i in days:
        month, day = calendar_keys()[i]
        usable = np.isfinite(u_all) & np.isfinite(v_all)
        pooled = pool_mask(dates, month, day, 1951, 2025, 15) & usable
        target = (index == i) & usable
        union = np.flatnonzero(pooled | target)
        result = {f: fit_family(f, u_all[pooled], v_all[pooled]) for f in FAMILIES}
        best = min(result, key=lambda f: result[f][1])
        theta = result[best][0]
        p = np.full(len(dates), np.nan)
        p[union] = joint_probability(best, theta, u_all[union], v_all[union])
        mine.iloc[np.flatnonzero(target)] = gringorten_normal(p[pooled], p[target])
        label = f"{month:02d}-{day:02d}"
        fits[label] = {
            "n": int(pooled.sum()),
            "family": best,
            "saved_family": saved_family[i],
            "theta": [float(t) for t in theta],
            "aic": {f: float(result[f][1]) for f in FAMILIES},
            "saved_aic": saved_aic[i],
        }
    picked = np.isin(index, days)
    report.detail["V4:fits"] = fits
    report.series("V4", "SCDHI (24 calendar days)", mine[picked], indices["SCDHI"][picked], 0.02)
    differing = {k: v for k, v in fits.items() if v["family"] != v["saved_family"]}
    report.add("V4", "calendar days with a different family", len(differing), "none", "FINDING")
    for key, value in differing.items():
        print("   ", key, value["family"], value["saved_family"], value["aic"], value["saved_aic"])


def check_v5(report, indices, recomputed, params):
    sources = {
        "H1_p95": ("H1", 0.95, 1951),
        "D1_p90": ("D1", 0.90, 1951),
        "D5_p90": ("D5", 0.90, 2001),
        "SCDHI_p10": ("SCDHI", 0.10, 1951),
    }
    detail = {}
    for key, (name, q, first_year) in sources.items():
        season = indices.index.month.isin(JJAS) & (indices.index.year >= first_year) & (indices.index.year <= 2025)
        series = recomputed[name] if name in recomputed else indices[name]
        sample = np.sort(series[season].dropna().values)
        position = q * (sample.size - 1)
        low = int(np.floor(position))
        value = sample[low] + (position - low) * (sample[min(low + 1, sample.size - 1)] - sample[low])
        diff = abs(value - params["thresholds"][key])
        detail[key] = {
            "mine": float(value),
            "saved": params["thresholds"][key],
            "n": int(sample.size),
            "input": "recomputed" if name in recomputed else "saved series",
        }
        report.add("V5", key, f"{diff:.3e}", 1e-3, "PASS" if diff <= 1e-3 else "FAIL")
    report.detail["V5:thresholds"] = detail


def pooled_on_slots(x, first_year, last_year, standardise):
    dates = x.index
    slots = calendar_index(dates)
    values = x.values
    out = np.full(len(x), np.nan)
    for i in range(365):
        sample = values[slot_pool_mask(dates, slots, i, first_year, last_year, 15)]
        sample = sample[np.isfinite(sample)]
        out[slots == i] = standardise(sample, values[slots == i])
    return pd.Series(out, index=dates)


def diagnose_pooling(report, indices, mine):
    def zscore(sample, targets):
        return (targets - sample.mean()) / sample.std(ddof=1)

    def spi(sample, targets):
        return -gamma_spi(sample, targets)

    def sapei(sample, targets):
        return -special.ndtri(glo_cdf(targets, *glo_params(*lmoments_order(sample))))

    members = json.loads(config.CDEC_BASELINE_PATH.read_text())["members"]["total_af"]
    storage = read_csv_dates("cdec_storage_daily.csv")[members].sum(axis=1, min_count=len(members))
    storage = storage.reindex(pd.date_range(storage.index.min(), indices.index.max()))
    alternative = {
        "H5": ("V2", pooled_on_slots(indices["H1"], 1951, 2025, zscore), 1e-6),
        "D5": ("V2", -pooled_on_slots(storage.shift(1).reindex(indices.index), 2001, 2025, zscore), 1e-6),
        "D5_lag2": ("V2", -pooled_on_slots(storage.shift(2).reindex(indices.index), 2001, 2025, zscore), 1e-6),
        "D1": ("V3", pooled_on_slots(indices["P_D"].rolling(365).apply(np.sum, raw=True), 1951, 2025, spi), 1e-3),
        "D2": ("V3", pooled_on_slots(indices["WB_D"].rolling(365).apply(np.sum, raw=True), 1951, 2025, sapei), 1e-3),
    }
    slots = calendar_index(indices.index)
    touches_leap = np.abs(slots - 58) <= 15
    for name, (check, series, tol) in alternative.items():
        first = (mine[name] - indices[name]).abs()
        again = compare(series, indices[name], tol)
        entry = report.detail[f"{check}:{name}"]
        entry["cause"] = (
            "29 February pooling convention: the product places 29 February in the 28 February slot of a 365-day "
            "calendar, so leap years give 32 days to windows that cover it; the first route took 31 actual days"
        )
        entry["max_abs_diff_windows_without_29_feb"] = float(first[~touches_leap].max())
        entry["max_abs_diff_with_365_slot_pool"] = again["max_abs_diff"]
        report.add(
            check,
            f"{name} cause check: 365-slot pool",
            f"{again['max_abs_diff']:.3e} (elsewhere {entry['max_abs_diff_windows_without_29_feb']:.1e})",
            tol,
            "FINDING",
        )


def read_day_file(path):
    frame = pd.read_csv(path, dtype={"Time": str})
    frame.columns = [c.strip().lower() for c in frame.columns]
    frame = frame[frame["time"].notna()]
    minutes = np.array([int(t.split(":")[0]) * 60 + int(t.split(":")[1]) for t in frame["time"]])
    rising = np.concatenate([[True], np.diff(minutes) > 0])
    keep = np.logical_and.accumulate(rising)
    frame = frame[keep]
    hours = minutes[keep] // 60
    values = frame.drop(columns="time").apply(pd.to_numeric, errors="coerce")
    return values.groupby(hours).mean().reindex(range(24))


def read_caiso_hours():
    folder = config.CAISO_RAW_DIR / "todays_outlook"
    pieces = []
    for demand_path in sorted(folder.glob("*_demand.csv")):
        stamp = demand_path.name[:8]
        day = pd.Timestamp(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}")
        fuel_path = folder / f"{stamp}_fuelsource.csv"
        if day > LAST_OUTCOME_DATE or not fuel_path.exists():
            continue
        demand = read_day_file(demand_path)[["current demand"]]
        fuel = read_day_file(fuel_path).reindex(columns=ALL_SUPPLY)
        hours = pd.concat([demand, fuel], axis=1)
        hours.index = day + pd.to_timedelta(np.arange(24), unit="h")
        pieces.append(hours)
    return pd.concat(pieces).rename(columns={"current demand": "demand"})


def evening_mean(hourly):
    part = hourly[hourly.index.hour.isin(EVENING)]
    grouped = part.groupby(part.index.normalize())
    mean = grouped.mean()
    return mean.where(grouped.count() == len(EVENING))


def complete_day(hourly, how):
    grouped = hourly.groupby(hourly.index.normalize())
    value = getattr(grouped, how)()
    return value.where(grouped.count() == 24)


def outcomes_from_hours(hours):
    r = hours["demand"] - hours[SUPPLY].sum(axis=1, min_count=len(SUPPLY))
    hydro = hours[["large hydro", "small hydro"]].sum(axis=1, min_count=2)
    frame = pd.DataFrame(
        {
            "R": r,
            "imports": hours["imports"],
            "batteries": hours["batteries"],
            "O2": r - hours["imports"] - hours["batteries"],
            "gas_coal": hours["natural gas"] + hours["coal"],
        }
    )
    closure = hours["demand"] - hours[ALL_SUPPLY].sum(axis=1, min_count=len(ALL_SUPPLY))
    return {
        "O1": complete_day(hours["demand"], "max"),
        "O2": evening_mean(frame["O2"]),
        "O2_reported": evening_mean(frame["gas_coal"]),
        "O3": complete_day(hydro, "sum"),
        "O4": evening_mean(frame["imports"]),
        "O5": evening_mean(frame["R"]),
        "O6": evening_mean(frame["batteries"]),
        "closure_evening": evening_mean(closure),
    }


def check_v6(report, outcomes, hours):
    saved = outcomes[outcomes.index <= LAST_OUTCOME_DATE]
    season = hours[hours.index.month.isin(JJAS)]
    mine = outcomes_from_hours(season)
    for name in ("O1", "O2", "O2_reported", "O3", "O4", "O5", "O6"):
        report.series("V6", name, mine[name].reindex(saved.index), saved[name], 0.01)
    return mine


def read_eia():
    pieces = []
    for path in sorted(config.EIA930_RAW_DIR.glob("EIA930_BALANCE_*.csv")):
        header = pd.read_csv(path, nrows=0).columns
        wind = [c for c in header if c.startswith("Net Generation (MW) from Wind") and c.endswith("(Adjusted)")]
        wanted = [
            "Balancing Authority",
            "UTC Time at End of Hour",
            "Demand Forecast (MW)",
            "Demand (MW) (Adjusted)",
        ] + wind
        for chunk in pd.read_csv(path, usecols=wanted, chunksize=200000, thousands=",", low_memory=False):
            chunk = chunk[chunk["Balancing Authority"] == "CISO"]
            if chunk.empty:
                continue
            end = pd.to_datetime(chunk["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p")
            numbers = chunk[wind].apply(pd.to_numeric, errors="coerce")
            pieces.append(
                pd.DataFrame(
                    {
                        "utc": end - pd.Timedelta(hours=1),
                        "demand": pd.to_numeric(chunk["Demand (MW) (Adjusted)"], errors="coerce"),
                        "forecast": pd.to_numeric(chunk["Demand Forecast (MW)"], errors="coerce"),
                        "wind": numbers.sum(axis=1, min_count=1),
                    }
                )
            )
    eia = pd.concat(pieces).set_index("utc").sort_index()
    if eia.index.has_duplicates:
        raise ValueError("duplicate EIA-930 hours")
    eia = eia.reindex(pd.date_range(eia.index.min(), eia.index.max(), freq="h"))
    local = eia.index.tz_localize("UTC").tz_convert(TZ).tz_localize(None)
    eia = eia[local <= LAST_OUTCOME_DATE + pd.Timedelta(hours=23)]
    local = local[local <= LAST_OUTCOME_DATE + pd.Timedelta(hours=23)]
    return eia, local


def shift_correlations(first, second, keep, shifts=(-2, -1, 0, 1, 2)):
    d1 = first.diff()
    d2 = second.diff()
    out = {}
    for k in shifts:
        pair = pd.DataFrame({"a": d1, "b": d2.shift(-k)})[keep].dropna()
        out[k] = (float(pair["a"].corr(pair["b"])), int(len(pair)))
    return out


def check_v7(report, eia, local):
    season = np.isin(local.month, JJAS)
    periods = []
    for year in range(2015, 2026):
        if year == 2022:
            periods.append(("2022 to 06-15", (local.year == 2022) & (local < pd.Timestamp("2022-06-16")) & season))
            periods.append(("2022 from 06-16", (local.year == 2022) & (local >= pd.Timestamp("2022-06-16")) & season))
        else:
            periods.append((str(year), (local.year == year) & season))
    table = []
    for label, keep in periods:
        result = shift_correlations(eia["demand"], eia["forecast"], keep)
        best = max(result, key=lambda k: result[k][0])
        table.append({"period": label, **{f"shift_{k}": result[k][0] for k in result}, "best": best, "n": result[0][1]})
    table = pd.DataFrame(table)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    report.detail["V7:correlations"] = table.to_dict("records")
    off = table.loc[table["best"] != 0, "period"].tolist()
    for row in table.itertuples():
        report.add("V7", f"best shift {row.period}", int(row.best), "0", "FINDING")
    verdict = "fcst_err_evening stands" if not off else "fcst_err_evening NOT USABLE until decided: " + "; ".join(off)
    report.add("V7", "rule outcome", verdict, "none", "FINDING")


def caiso_utc(index):
    return index.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC").tz_localize(None)


def clock_offsets(caiso, eia, column_caiso, column_eia, periods):
    series = caiso[column_caiso].copy()
    stamps = caiso_utc(series.index)
    series.index = stamps
    series = series[series.index.notna()]
    series = series[~series.index.duplicated()]
    offsets = []
    local = series.index.tz_localize("UTC").tz_convert(TZ).tz_localize(None)
    full = series.reindex(eia.index)
    full_local = eia.index.tz_localize("UTC").tz_convert(TZ).tz_localize(None)
    for first, last in periods:
        keep = (full_local >= pd.Timestamp(first)) & (full_local < pd.Timestamp(last) + pd.Timedelta(days=1))
        result = shift_correlations(full, eia[column_eia], keep)
        best = max(result, key=lambda k: result[k][0])
        offsets.append({"first": first, "last": last, "offset": best, "correlations": {k: v[0] for k, v in result.items()}})
    return offsets, len(local)


def eia_on_caiso_clock(index, eia_column, offsets):
    stamps = caiso_utc(index)
    out = np.full(len(index), np.nan)
    for entry in offsets:
        keep = (index >= pd.Timestamp(entry["first"])) & (index < pd.Timestamp(entry["last"]) + pd.Timedelta(days=1))
        shifted = stamps[keep] + pd.Timedelta(hours=entry["offset"])
        out[keep] = eia_column.reindex(shifted).values
    return pd.Series(out, index=index)


def check_forecast_window(report, outcomes, hours, eia, local):
    offsets, _ = clock_offsets(
        hours, eia, "demand", "demand", [("2018-06-01", "2022-06-15"), ("2022-06-16", "2025-12-31")]
    )
    report.detail["V7:demand_clock_offsets"] = offsets
    saved = outcomes.loc[outcomes.index <= LAST_OUTCOME_DATE, "fcst_err_evening"]
    error = eia["demand"] - eia["forecast"]
    on_eia = error.copy()
    on_eia.index = local
    on_eia = evening_mean(on_eia[np.isin(on_eia.index.month, JJAS)])
    season = hours.index[hours.index.month.isin(JJAS)]
    on_caiso = evening_mean(eia_on_caiso_clock(season, error, offsets))
    candidates = {
        "EIA stamps, demand - forecast": on_eia,
        "EIA stamps, forecast - demand": -on_eia,
        "CAISO clock, demand - forecast": on_caiso,
        "CAISO clock, forecast - demand": -on_caiso,
    }
    scores = {}
    for name, series in candidates.items():
        a = series.reindex(saved.index)
        for label, years in (("2018-2025", range(2018, 2026)), ("2015-2017", range(2015, 2018))):
            part = saved.index.year.isin(years) & saved.notna()
            if part.sum():
                share = float(((a[part] - saved[part]).abs() <= 0.01).mean())
                scores.setdefault(name, {})[label] = share
    report.detail["V7:fcst_err_evening_window_match_shares"] = scores
    for name, share in scores.items():
        text = " ".join(f"{k}:{v:.4f}" for k, v in share.items())
        report.add("V7", f"match share {name}", text, "0.01 MW", "FINDING")


def check_v8(report, outcomes, hours, eia, mine):
    periods = [("2018-07-01", "2022-06-15"), ("2022-06-16", "2023-10-31"), ("2023-11-01", "2025-12-31")]
    offsets, _ = clock_offsets(hours, eia, "wind", "wind", periods)
    report.detail["V8:wind_clock_offsets"] = offsets
    season = hours[hours.index.month.isin(JJAS)]
    eia_wind = evening_mean(eia_on_caiso_clock(season.index, eia["wind"], offsets))
    caiso_wind = evening_mean(season["wind"])
    closure = mine["closure_evening"]
    frame = pd.DataFrame({"caiso": closure, "eia": closure + caiso_wind - eia_wind}).dropna()
    table = []
    for year, part in frame.groupby(frame.index.year):
        table.append(
            {
                "year": int(year),
                "days": int(len(part)),
                "median_abs_closure_caisoWind": float(part["caiso"].abs().median()),
                "share_below_500_caisoWind": float((part["caiso"].abs() < 500).mean()),
                "median_abs_closure_eiaWind": float(part["eia"].abs().median()),
                "share_below_500_eiaWind": float((part["eia"].abs() < 500).mean()),
            }
        )
    table = pd.DataFrame(table)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    report.detail["V8:closure_by_year"] = table.to_dict("records")
    for row in table.itertuples():
        report.add(
            "V8",
            f"{row.year} median abs closure MW (CAISO / EIA wind)",
            f"{row.median_abs_closure_caisoWind:.0f} / {row.median_abs_closure_eiaWind:.0f}",
            "none",
            "FINDING",
        )
        report.add(
            "V8",
            f"{row.year} share below 500 MW (CAISO / EIA wind)",
            f"{row.share_below_500_caisoWind:.3f} / {row.share_below_500_eiaWind:.3f}",
            "none",
            "FINDING",
        )
    saved = outcomes.loc[outcomes.index <= LAST_OUTCOME_DATE, "closure_evening"]
    result = compare(closure.reindex(saved.index), saved, 0.01)
    report.detail["V8:closure_evening_vs_saved"] = result
    report.add("V8", "closure_evening rebuilt vs saved", f"{result['max_abs_diff']:.3e}", "none", "FINDING")


def nth_weekday(year, month, weekday, n):
    first = dt.date(year, month, 1)
    return first + dt.timedelta((weekday - first.weekday()) % 7 + 7 * (n - 1))


def last_weekday(year, month, weekday):
    end = dt.date(year + month // 12, month % 12 + 1, 1) - dt.timedelta(1)
    return end - dt.timedelta((end.weekday() - weekday) % 7)


def california_holidays(year):
    fixed = [dt.date(year, 1, 1), dt.date(year, 3, 31), dt.date(year, 7, 4), dt.date(year, 11, 11), dt.date(year, 12, 25)]
    days = set(fixed)
    days |= {d + dt.timedelta(1) for d in fixed if d.weekday() == 6}
    thanksgiving = nth_weekday(year, 11, 3, 4)
    days |= {
        nth_weekday(year, 1, 0, 3),
        nth_weekday(year, 2, 0, 3),
        last_weekday(year, 5, 0),
        nth_weekday(year, 9, 0, 1),
        thanksgiving,
        thanksgiving + dt.timedelta(1),
    }
    return days


def carry_forward(dates, price_dates, prices):
    pos = np.searchsorted(price_dates, dates, side="right") - 1
    value = np.where(pos >= 0, prices[np.maximum(pos, 0)], np.nan)
    carried = (dates - price_dates[np.maximum(pos, 0)]).astype("int64")
    return value, carried


def check_v9(report):
    controls = read_csv_dates("controls_daily.csv")
    dates = controls.index
    expected = pd.date_range("2015-01-01", "2026-09-30")
    report.add("V9", "date index 2015-01-01 to 2026-09-30", int(len(expected.symmetric_difference(dates))), 0,
               "PASS" if dates.equals(expected) else "FAIL")
    weekday = (dates.values.astype("datetime64[D]").astype("int64") + 3) % 7
    holidays = set().union(*[california_holidays(y) for y in range(2014, 2028)])
    holiday = np.array([int(d.date() in holidays) for d in dates])
    book = xlrd.open_workbook(config.DATA_RAW / "eia_gas" / "RNGWHHDd.xls")
    sheet = book.sheet_by_name("Data 1")
    rows = [sheet.row_values(i) for i in range(3, sheet.nrows)]
    rows = [(r[0], r[1]) for r in rows if r[0] != "" and r[1] != ""]
    price_dates = np.array([xlrd.xldate_as_datetime(r[0], book.datemode).date() for r in rows], dtype="datetime64[D]")
    prices = np.array([r[1] for r in rows], dtype="float64")
    order = np.argsort(price_dates)
    value, carried = carry_forward(dates.values.astype("datetime64[D]"), price_dates[order], prices[order])
    mine = {
        "day_of_week": weekday,
        "ca_holiday": holiday,
        "henry_hub_usd_mmbtu": value,
        "gas_carried_days": carried,
        "gas_gap_over_4_days": (carried > 4).astype(int),
    }
    for name, series in mine.items():
        saved = controls[name].values.astype("float64")
        bad = ~((series.astype("float64") == saved) | (np.isnan(series.astype("float64")) & np.isnan(saved)))
        examples = [str(d.date()) for d in dates[bad][:40]]
        report.detail[f"V9:{name}"] = {"mismatch_days": int(bad.sum()), "dates": examples}
        report.add("V9", name, int(bad.sum()), 0, "PASS" if not bad.any() else "FAIL")
    flags = report.detail["V9:ca_holiday"]
    flags["cause"] = (
        "definition: the product uses the holidays library US-CA calendar (adds Susan B. Anthony Day, Juneteenth "
        "and Friday observance of Saturday holidays); the first route used a fixed list without them"
    )
    flags["june_to_september_mismatch_days"] = int(sum(int(d[5:7]) in JJAS for d in flags["dates"]))
    report.add("V9", "ca_holiday mismatches in June-September", flags["june_to_september_mismatch_days"], "none",
               "FINDING")


def main():
    report = Report()
    indices = read_csv_dates("indices_daily.csv")
    params = json.loads(config.INDICES_PARAMS_PATH.read_text())
    check_v1(report, indices)
    v2 = check_v2(report, indices)
    v3 = check_v3(report, indices)
    check_v4(report, indices, v2["H5"], v3["D2"], params)
    check_v5(report, indices, {"H1": indices["H1"], "D1": v3["D1"], "D5": v2["D5"]}, params)
    diagnose_pooling(report, indices, {**v2, **v3})
    check_v9(report)
    del indices, v2, v3
    outcomes = read_csv_dates("outcomes_daily.csv")
    hours = read_caiso_hours()
    mine = check_v6(report, outcomes, hours)
    eia, local = read_eia()
    check_v7(report, eia, local)
    check_forecast_window(report, outcomes, hours, eia, local)
    check_v8(report, outcomes, hours, eia, mine)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    report.detail["peak_memory_gb"] = peak
    report.write()
    print(f"peak memory {peak:.2f} GB")


if __name__ == "__main__":
    main()
