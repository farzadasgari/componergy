import numpy as np
from scipy import special

from componergy.daily.indices import aggregate

LONG_WINDOW = 365
SHORT_WINDOW = 90
PROBABILITY_CLIP = 1e-10
MIN_POSITIVE = 10
NEWTON_STEPS = 50
NEWTON_TOLERANCE = 1e-13
INDEX_SOURCES = {
    "D1": ("P_D", LONG_WINDOW, "spi"),
    "D2": ("WB_D", LONG_WINDOW, "sapei"),
    "D3": ("P_D", SHORT_WINDOW, "spi"),
    "D4": ("WB_D", SHORT_WINDOW, "sapei"),
}


def to_normal(probability):
    return special.ndtri(np.clip(probability, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP))


def trailing_sum(values, window):
    values = np.asarray(values, dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("trailing sums need a series with no missing values")
    out = np.full(values.shape, np.nan)
    if values.shape[0] < window:
        return out
    zero = np.zeros((1, *values.shape[1:]))
    total = np.concatenate([zero, np.cumsum(values, axis=0)])
    nonzero = np.concatenate([zero, np.cumsum(values != 0, axis=0)])
    sums = total[window:] - total[:-window]
    out[window - 1 :] = np.where(nonzero[window:] - nonzero[:-window] == 0, 0.0, sums)
    return out


def _complete_rows(sample):
    finite = np.isfinite(sample)
    complete = finite.all(axis=1)
    if not np.array_equal(complete, finite.any(axis=1)):
        raise ValueError("series do not share one missing pattern")
    return sample[complete]


def fit_gamma(sample):
    positive = sample > 0
    count = positive.sum(axis=0)
    usable = count >= MIN_POSITIVE
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(positive, sample, 0.0).sum(axis=0) / count
        mean_log = np.log(np.where(positive, sample, 1.0)).sum(axis=0) / count
        spread = np.log(mean) - mean_log
    usable = usable & (spread > 0)
    spread = np.where(usable, spread, 1.0)
    shape = (3.0 - spread + np.sqrt((spread - 3.0) ** 2 + 24.0 * spread)) / (12.0 * spread)
    for _ in range(NEWTON_STEPS):
        step = (np.log(shape) - special.psi(shape) - spread) / (1.0 / shape - special.polygamma(1, shape))
        updated = np.where(shape - step > 0, shape - step, shape / 2.0)
        converged = np.abs(updated - shape) <= NEWTON_TOLERANCE * shape
        shape = updated
        if converged.all():
            break
    shape = np.where(usable, shape, np.nan)
    with np.errstate(invalid="ignore"):
        scale = mean / shape
    return shape, scale


def spi_probability(x, zero_count, size, shape, scale):
    share = zero_count / size
    with np.errstate(invalid="ignore"):
        positive = share + (1.0 - share) * special.gammainc(shape, np.maximum(x, 0.0) / scale)
    probability = np.where(x > 0, positive, (zero_count + 1.0) / (2.0 * (size + 1.0)))
    return np.where(np.isfinite(x) & np.isfinite(shape), probability, np.nan)


def spi(values, pools, targets):
    values = np.asarray(values, dtype="float64")
    flat = values[:, None] if values.ndim == 1 else values
    index = np.full(flat.shape, np.nan)
    params = {name: np.full((len(pools), flat.shape[1]), np.nan) for name in ("shape", "scale", "q")}
    params["n0"] = np.zeros((len(pools), flat.shape[1]), dtype=int)
    params["n"] = np.zeros(len(pools), dtype=int)
    for day, (pool, target) in enumerate(zip(pools, targets)):
        sample = _complete_rows(flat[pool])
        size = sample.shape[0]
        zero_count = (sample == 0).sum(axis=0)
        shape, scale = fit_gamma(sample)
        index[target] = to_normal(spi_probability(flat[target], zero_count, size, shape, scale))
        params["shape"][day], params["scale"][day] = shape, scale
        params["q"][day], params["n0"][day], params["n"][day] = zero_count / size, zero_count, size
    return _squeeze(values, index, params)


def fit_loglogistic(sample):
    ordered = np.sort(sample, axis=0)
    size = ordered.shape[0]
    rank = np.arange(1, size + 1, dtype="float64")
    w0 = ordered.sum(axis=0) / size
    w1 = ((size - rank) / (size - 1.0)) @ ordered / size
    w2 = ((size - rank) * (size - rank - 1.0) / ((size - 1.0) * (size - 2.0))) @ ordered / size
    beta = (2.0 * w1 - w0) / (6.0 * w1 - w0 - 6.0 * w2)
    product = special.gamma(1.0 + 1.0 / beta) * special.gamma(1.0 - 1.0 / beta)
    alpha = (w0 - 2.0 * w1) * beta / product
    gamma = w0 - alpha * product
    return alpha, beta, gamma


def loglogistic_cdf(x, alpha, beta, gamma):
    with np.errstate(invalid="ignore", divide="ignore"):
        reduced = (x - gamma) / alpha
        inside = special.expit(beta * np.log(reduced))
    outside = np.where(beta > 0, 0.0, 1.0)
    probability = np.where(reduced > 0, inside, outside)
    return np.where(np.isfinite(x), probability, np.nan)


def sapei(values, pools, targets):
    values = np.asarray(values, dtype="float64")
    flat = values[:, None] if values.ndim == 1 else values
    index = np.full(flat.shape, np.nan)
    params = {name: np.full((len(pools), flat.shape[1]), np.nan) for name in ("alpha", "beta", "gamma")}
    params["n"] = np.zeros(len(pools), dtype=int)
    for day, (pool, target) in enumerate(zip(pools, targets)):
        sample = _complete_rows(flat[pool])
        alpha, beta, gamma = fit_loglogistic(sample)
        index[target] = to_normal(loglogistic_cdf(flat[target], alpha, beta, gamma))
        params["alpha"][day], params["beta"][day], params["gamma"][day] = alpha, beta, gamma
        params["n"][day] = sample.shape[0]
    return _squeeze(values, index, params)


def _squeeze(values, index, params):
    if values.ndim > 1:
        return index, params
    return index[:, 0], {name: p[:, 0] if p.ndim == 2 else p for name, p in params.items()}


def standardize(sums, kind, pools, targets):
    return spi(sums, pools, targets) if kind == "spi" else sapei(sums, pools, targets)


def window_pools(window, pooled, same_day):
    return same_day if window == SHORT_WINDOW else pooled


def dryness_indices(p_d, wb_d, pooled, same_day, targets):
    sources = {"P_D": p_d, "WB_D": wb_d}
    columns, params, sums = {}, {}, {}
    for name, (source, window, kind) in INDEX_SOURCES.items():
        sums[name] = trailing_sum(sources[source], window)
        index, params[name] = standardize(sums[name], kind, window_pools(window, pooled, same_day), targets)
        columns[name] = -index
    return columns, params, sums


def standardize_cell_chunk(p_path, wb_path, weights, dates):
    weights = np.asarray(weights, dtype="float64")
    sources = {"P_D": aggregate.read_cells(p_path, weights.size), "WB_D": aggregate.read_cells(wb_path, weights.size)}
    pooled = aggregate.calendar_pools(dates)
    same_day = aggregate.same_day_pools(dates)
    targets = aggregate.calendar_targets(dates)
    sums, counts = {}, {}
    for name, (source, window, kind) in INDEX_SOURCES.items():
        trailing = trailing_sum(sources[source], window)
        index, params = standardize(trailing, kind, window_pools(window, pooled, same_day), targets)
        sums[name] = -index @ weights
        valid = np.isfinite(trailing)
        counts[f"{name}_cell_days_unfitted"] = int((valid & ~np.isfinite(index)).sum())
        counts[f"{name}_cell_days_extreme"] = int((np.abs(index) > 3.5).sum())
        if kind == "spi":
            counts[f"{name}_cell_pools_with_zeros"] = int((params["n0"] > 0).sum())
        else:
            counts[f"{name}_cell_pools_negative_beta"] = int((params["beta"] < 0).sum())
    return sums, counts
