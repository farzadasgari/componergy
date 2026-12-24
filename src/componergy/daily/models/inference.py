import numpy as np
from scipy import stats

LEVEL = 0.05
RANK_TOLERANCE = 1e-9
BLOCK_TOLERANCE = 1e-10
TIE_TOLERANCE = 1e-9
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
CHUNK = 500
DOUBLINGS = 30
BISECTIONS = 30


def spline_knots(values, df):
    return np.quantile(np.asarray(values, dtype=float), np.linspace(0.0, 1.0, df + 1))


def natural_basis(values, knots):
    span = knots[-1] - knots[0]
    z = (np.asarray(values, dtype=float) - knots[0]) / span
    k = (np.asarray(knots, dtype=float) - knots[0]) / span

    def part(j):
        return (np.maximum(z - k[j], 0.0) ** 3 - np.maximum(z - k[-1], 0.0) ** 3) / (k[-1] - k[j])

    return np.column_stack([z] + [part(j) - part(len(k) - 2) for j in range(len(k) - 2)])


def decompose(x):
    scale = np.sqrt((x**2).sum(axis=0))
    if (scale == 0).any():
        raise ValueError("a design column is zero")
    u, s, vt = np.linalg.svd(x / scale, full_matrices=False)
    if s[-1] < RANK_TOLERANCE * s[0]:
        raise ValueError("the design matrix is rank deficient")
    return u, s, vt, scale


def rank(x):
    s = np.linalg.svd(x / np.maximum(np.sqrt((x**2).sum(axis=0)), 1e-300), compute_uv=False)
    return int((s > RANK_TOLERANCE * s[0]).sum())


def weights(x, column):
    u, s, vt, scale = decompose(x)
    return u, u @ (vt[:, column] / s) / scale[column]


def estimable_weights(x, column):
    scale = np.sqrt((x**2).sum(axis=0))
    if scale[column] == 0:
        raise ValueError("the target column is zero")
    scale = np.where(scale == 0, 1.0, scale)
    u, s, vt = np.linalg.svd(x / scale, full_matrices=False)
    keep = s >= RANK_TOLERANCE * s[0]
    if np.sqrt((vt[~keep, column] ** 2).sum()) > RANK_TOLERANCE**0.5:
        raise ValueError("the target column is not identified")
    return u[:, keep] @ (vt[keep, column] / s[keep]) / scale[column]


def add_identified(x, columns):
    kept, absorbed = [], []
    for name, column in columns.items():
        trial = np.column_stack([x, column])
        if rank(trial) > rank(x):
            x = trial
            kept.append(name)
        else:
            absorbed.append(name)
    return x, kept, absorbed


def residual(q, v):
    return v - q @ (q.T @ v)


def members(groups):
    return [np.flatnonzero(groups == label) for label in np.unique(groups)]


def embed(values, rows):
    out = np.zeros((len(values), len(rows)))
    for g, index in enumerate(rows):
        out[index, g] = values[index]
    return out


def score_map(q, b, rows):
    return residual(q, embed(b, rows)).T


def top_leverage(values, rows):
    return int(np.argmax([(values[index] ** 2).sum() for index in rows]))


def cr2(x, column, groups):
    q, b = weights(x, column)
    rows = members(groups)
    adjusted = np.zeros((len(b), len(rows)))
    for g, index in enumerate(rows):
        values, vectors = np.linalg.eigh(np.eye(len(index)) - q[index] @ q[index].T)
        keep = values > BLOCK_TOLERANCE
        root = np.where(keep, 1.0 / np.sqrt(np.where(keep, values, 1.0)), 0.0)
        adjusted[index, g] = vectors @ (root * (vectors.T @ b[index]))
    scores = residual(q, adjusted).T
    gram = scores @ scores.T
    return b, scores, float(np.trace(gram) ** 2 / (gram**2).sum())


def jackknife_map(x, column, groups):
    rows = members(groups)
    out = np.zeros((len(rows), len(x)))
    for g, index in enumerate(rows):
        keep = np.ones(len(x), dtype=bool)
        keep[index] = False
        try:
            out[g, keep] = weights(x[keep], column)[1]
        except ValueError:
            try:
                out[g, keep] = estimable_weights(x[keep], column)
            except ValueError:
                out[g] = np.nan
    return out


def t_bounds(estimate, se, df):
    half = stats.t.ppf(1 - LEVEL / 2, df) * se
    return estimate - half, estimate + half


def t_outcome(estimate, lo, hi, drop, truth):
    return {
        "estimate": estimate,
        "lo": lo,
        "hi": hi,
        "drop": drop,
        "reject": (lo > 0) | (hi < 0),
        "cover": (lo <= truth) & (truth <= hi),
        "failed": ~(np.isfinite(lo) & np.isfinite(hi) & np.isfinite(estimate)),
    }


def shifted_t(estimate, se, df, drop, grid):
    lo, hi = t_bounds(estimate, se, df)
    return {g: t_outcome(estimate + g, lo + g, hi + g, drop + g, g) for g in grid}


def sandwich_methods(x, column, groups, noise, grid):
    b, scores, df = cr2(x, column, groups)
    left_out = jackknife_map(x, column, groups)
    rows = members(groups)
    count = len(rows)
    estimate = b @ noise
    values = left_out @ noise
    drop = values[top_leverage(b, rows)]
    se2 = np.sqrt(((scores @ noise) ** 2).sum(axis=0))
    se3 = np.sqrt((count - 1) / count * ((values - values.mean(axis=0)) ** 2).sum(axis=0))
    return {
        "I-1": shifted_t(estimate, se2, df, drop, grid),
        "I-2 (G-1)": shifted_t(estimate, se3, count - 1, drop, grid),
        "I-2 (BM df)": shifted_t(estimate, se3, df, drop, grid),
    }


def p_value(g0, estimate, se, reference, added):
    a, b, alpha, beta, gamma = reference
    left = (a - g0 * b) ** 2 * se**2
    right = (estimate - g0) ** 2 * (alpha - 2 * g0 * beta + g0**2 * gamma)
    count = (left >= right * (1 - TIE_TOLERANCE)).sum(axis=0)
    return (added + count) / (added + len(a))


def bounds_by_inversion(accept, estimate, se):
    ends = []
    for sign in (-1.0, 1.0):
        inside = estimate.copy()
        outside = estimate + sign * 2 * se
        still = accept(outside)
        for _ in range(DOUBLINGS):
            if not still.any():
                break
            inside = np.where(still, outside, inside)
            outside = np.where(still, estimate + 2 * (outside - estimate), outside)
            still = accept(outside)
        unbounded = still
        for _ in range(BISECTIONS):
            middle = 0.5 * (inside + outside)
            ok = accept(middle)
            inside = np.where(ok, middle, inside)
            outside = np.where(ok, outside, middle)
        ends.append(np.where(unbounded, sign * np.inf, 0.5 * (inside + outside)))
    return ends


def invert(estimate, se, reference, added, grid):
    def p(g0):
        return p_value(g0, estimate, se, reference, added)

    lo, hi = bounds_by_inversion(lambda g0: p(g0) > LEVEL, estimate, se)
    zero = np.zeros_like(estimate)
    return {
        "lo": lo,
        "hi": hi,
        "cover": p(zero) > LEVEL,
        "reject": {g: p(zero - g) <= LEVEL for g in grid},
    }


def inverted_outcomes(parts, estimate, se, drop, grid):
    joined = {key: np.concatenate([part[key] for part in parts]) for key in ("lo", "hi", "cover")}
    failed = ~(np.isfinite(joined["lo"]) & np.isfinite(joined["hi"]) & np.isfinite(estimate) & (se > 0))
    return {
        g: {
            "estimate": estimate + g,
            "lo": joined["lo"] + g,
            "hi": joined["hi"] + g,
            "drop": drop + g,
            "reject": np.concatenate([part["reject"][g] for part in parts]),
            "cover": joined["cover"],
            "failed": failed,
        }
        for g in grid
    }


def webb_weights(draws, count, rng):
    return WEBB[rng.integers(0, len(WEBB), size=(draws, count))]


def wild_bootstrap(x, column, groups, noise, draws, grid):
    q, b = weights(x, column)
    rows = members(groups)
    count = len(rows)
    restricted = decompose(np.delete(x, column, axis=1))[0]
    scores = score_map(q, b, rows)
    numerators = score_map(restricted, b, rows)
    cross = np.concatenate([score_map(restricted, scores[h], rows) for h in range(count)])
    z = x[:, column]
    estimate = b @ noise
    se = np.sqrt(((scores @ noise) ** 2).sum(axis=0))
    drop = jackknife_map(x, column, groups)[top_leverage(b, rows)] @ noise
    fixed_numerator = (draws @ (numerators @ z))[:, None]
    fixed_scores = draws @ (cross @ z).reshape(count, count).T
    gamma = (fixed_scores**2).sum(axis=1)[:, None]
    parts = []
    for start in range(0, noise.shape[1], CHUNK):
        chunk = slice(start, start + CHUNK)
        a = draws @ (numerators @ noise[:, chunk])
        inner = (cross @ noise[:, chunk]).reshape(count, count, -1)
        alpha, beta = np.zeros_like(a), np.zeros_like(a)
        for h in range(count):
            part = draws @ inner[h]
            alpha += part**2
            beta += part * fixed_scores[:, h : h + 1]
        parts.append(invert(estimate[chunk], se[chunk], (a, fixed_numerator, alpha, beta, gamma), 0, grid))
    return inverted_outcomes(parts, estimate, se, drop, grid)


def reorderings(number, count, rng):
    return np.array([rng.permutation(count) for _ in range(number)])


def permuted_d(d, orders, year=None):
    count = orders.shape[1]
    table = d.reshape(count, -1)
    if year is None:
        return (table[order].ravel() for order in orders)
    means = table.mean(axis=1)
    trend = np.column_stack([np.ones(count), year])
    part = means - trend @ np.linalg.lstsq(trend, means, rcond=None)[0]
    return ((table - part[:, None] + part[order][:, None]).ravel() for order in orders)


def permutation(x, column, groups, alternatives, number, noise, grid):
    q, b = weights(x, column)
    rows = members(groups)
    count, size = len(rows), len(x)
    numerators = np.empty((number, size))
    maps = np.empty((number * count, size))
    trial = x.copy()
    for i, values in enumerate(alternatives):
        trial[:, column] = values
        other_q, other_b = weights(trial, column)
        numerators[i] = other_b
        maps[i * count : (i + 1) * count] = score_map(other_q, other_b, rows)
    z = x[:, column]
    estimate = b @ noise
    se = np.sqrt(((score_map(q, b, rows) @ noise) ** 2).sum(axis=0))
    drop = jackknife_map(x, column, groups)[top_leverage(b, rows)] @ noise
    fixed_numerator = (numerators @ z)[:, None]
    fixed_scores = (maps @ z).reshape(number, count)
    gamma = (fixed_scores**2).sum(axis=1)[:, None]
    parts = []
    for start in range(0, noise.shape[1], CHUNK):
        chunk = slice(start, start + CHUNK)
        a = numerators @ noise[:, chunk]
        inner = (maps @ noise[:, chunk]).reshape(number, count, -1)
        alpha = np.einsum("ngr,ngr->nr", inner, inner)
        beta = np.einsum("ngr,ng->nr", inner, fixed_scores)
        parts.append(invert(estimate[chunk], se[chunk], (a, fixed_numerator, alpha, beta, gamma), 1, grid))
    return inverted_outcomes(parts, estimate, se, drop, grid)


def first_stage(groups, hc, fixed, optional):
    rows = members(groups)
    count = len(rows)
    base = np.column_stack([embed(np.ones(len(hc)), rows), embed(hc, rows), fixed])
    base, kept, absorbed = add_identified(base, optional)
    u, s, vt, scale = decompose(base)
    slopes = (vt[:, count : 2 * count].T / s) @ u.T / scale[count : 2 * count, None]
    return slopes, kept, absorbed


def second_stage(slopes, z_summer, noise, z, grid):
    count, width = z_summer.shape
    if rank(z_summer) < width:
        raise ValueError("the second stage design is rank deficient")
    hat = np.linalg.pinv(z_summer)
    h = hat[1]
    maker = np.eye(count) - z_summer @ hat
    scale = np.linalg.inv(z_summer.T @ z_summer)[1, 1]
    df = count - width
    dropped = int(np.argmax(np.abs(h)))
    keep = np.arange(count) != dropped
    h_drop = np.zeros(count)
    h_drop[keep] = np.linalg.pinv(z_summer[keep])[1]
    slope_noise, slope_z = slopes @ noise, slopes @ z
    out = {}
    for g in grid:
        values = slope_noise + g * slope_z[:, None]
        estimate = h @ values
        se = np.sqrt(((maker @ values) ** 2).sum(axis=0) / df * scale)
        lo, hi = t_bounds(estimate, se, df)
        out[g] = t_outcome(estimate, lo, hi, h_drop @ values, g)
    return out
