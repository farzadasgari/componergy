import numpy as np
from scipy import special
from scipy.optimize import minimize_scalar

from componergy.daily.indices import dryness

FAMILIES = ("gaussian", "frank", "student_t", "rotated_gumbel")
N_PARAMS = {"gaussian": 1, "frank": 1, "student_t": 2, "rotated_gumbel": 1}
RHO_BOUND = 0.999
FRANK_BOUND = 35.0
FRANK_INDEPENDENCE = 1e-6
GUMBEL_BOUNDS = (1.0, 30.0)
NU_BOUNDS = (2.05, 200.0)
PARAM_TOLERANCE = 1e-8
LOG_NU_TOLERANCE = 1e-4
QUADRATURE_NODES = 129
QUADRATURE_LIMIT = 3.2
COMPOUND_PCT = 0.10


def clip_unit(values):
    return np.clip(values, dryness.PROBABILITY_CLIP, 1.0 - dryness.PROBABILITY_CLIP)


def _maximize(loglik, bounds, tolerance=PARAM_TOLERANCE):
    result = minimize_scalar(lambda p: -loglik(p), bounds=bounds, method="bounded", options={"xatol": tolerance})
    return float(result.x), float(-result.fun)


def gaussian_loglik(x, y, rho):
    rest = 1.0 - rho**2
    quadratic = rho**2 * (x @ x + y @ y) - 2.0 * rho * (x @ y)
    return -0.5 * x.size * np.log(rest) - quadratic / (2.0 * rest)


def frank_loglik(u, v, theta):
    if abs(theta) < FRANK_INDEPENDENCE:
        return 0.0
    full = -np.expm1(-theta)
    denominator = full - np.expm1(-theta * u) * np.expm1(-theta * v)
    return u.size * np.log(theta * full) - theta * (u.sum() + v.sum()) - 2.0 * np.log(np.abs(denominator)).sum()


def gumbel_loglik(a, b, theta):
    log_a, log_b = np.log(a), np.log(b)
    big_a, big_b = -log_a, -log_b
    w = big_a**theta + big_b**theta
    root = w ** (1.0 / theta)
    terms = (
        -root
        - log_a
        - log_b
        + (theta - 1.0) * (np.log(big_a) + np.log(big_b))
        + (1.0 / theta - 2.0) * np.log(w)
        + np.log(root + theta - 1.0)
    )
    return float(terms.sum())


def student_loglik(x, y, rho, nu):
    rest = 1.0 - rho**2
    constant = special.gammaln((nu + 2.0) / 2.0) + special.gammaln(nu / 2.0) - 2.0 * special.gammaln((nu + 1.0) / 2.0)
    joint = np.log1p((x**2 - 2.0 * rho * x * y + y**2) / (nu * rest))
    margins = np.log1p(x**2 / nu) + np.log1p(y**2 / nu)
    return float(x.size * (constant - 0.5 * np.log(rest)) - (nu + 2.0) / 2.0 * joint.sum() + (nu + 1.0) / 2.0 * margins.sum())


def fit_student(u, v):
    def inner(nu):
        x, y = special.stdtrit(nu, u), special.stdtrit(nu, v)
        return _maximize(lambda rho: student_loglik(x, y, rho, nu), (-RHO_BOUND, RHO_BOUND))

    bounds = (np.log(NU_BOUNDS[0]), np.log(NU_BOUNDS[1]))
    log_nu, _ = _maximize(lambda value: inner(np.exp(value))[1], bounds, LOG_NU_TOLERANCE)
    nu = float(np.exp(log_nu))
    rho, loglik = inner(nu)
    return {"rho": rho, "nu": nu}, loglik


def fit_copulas(u, v):
    u, v = clip_unit(np.asarray(u, dtype="float64")), clip_unit(np.asarray(v, dtype="float64"))
    x, y = special.ndtri(u), special.ndtri(v)
    rho, gaussian = _maximize(lambda p: gaussian_loglik(x, y, p), (-RHO_BOUND, RHO_BOUND))
    theta, frank = _maximize(lambda p: frank_loglik(u, v, p), (-FRANK_BOUND, FRANK_BOUND))
    student_params, student = fit_student(u, v)
    reflected = clip_unit(1.0 - v)
    gumbel_theta, gumbel = _maximize(lambda p: gumbel_loglik(u, reflected, p), GUMBEL_BOUNDS)
    fitted = {
        "gaussian": ({"rho": rho}, gaussian),
        "frank": ({"theta": theta}, frank),
        "student_t": (student_params, student),
        "rotated_gumbel": ({"theta": gumbel_theta}, gumbel),
    }
    return {
        name: {"params": params, "loglik": float(loglik), "aic": float(2.0 * N_PARAMS[name] - 2.0 * loglik)}
        for name, (params, loglik) in fitted.items()
    }


def select_family(fits):
    return min(FAMILIES, key=lambda name: fits[name]["aic"])


def bivariate_normal_cdf(h, k, rho):
    h = np.where(h == 0, 1e-300, h)
    k = np.where(k == 0, 1e-300, k)
    scale = np.sqrt(1.0 - rho**2)
    with np.errstate(over="ignore"):
        slope_h = (k / h - rho) / scale
        slope_k = (h / k - rho) / scale
    offset = np.where((h > 0) == (k > 0), 0.0, 0.5)
    return 0.5 * (special.ndtr(h) + special.ndtr(k)) - special.owens_t(h, slope_h) - special.owens_t(k, slope_k) - offset


def _quadrature():
    t, step = np.linspace(-QUADRATURE_LIMIT, QUADRATURE_LIMIT, QUADRATURE_NODES, retstep=True)
    g = np.pi / 2.0 * np.sinh(t)
    nodes = special.expit(2.0 * g)
    weights = step * np.pi / 4.0 * np.cosh(t) / np.cosh(g) ** 2
    return nodes, weights


def student_joint(u, v, rho, nu):
    nodes, weights = _quadrature()
    y = special.stdtrit(nu, v)[:, None]
    s = np.minimum(u[:, None] + (1.0 - u[:, None]) * nodes[None, :], 1.0 - 1e-16)
    x = special.stdtrit(nu, s)
    scale = np.sqrt((nu + x**2) * (1.0 - rho**2) / (nu + 1.0))
    conditional = special.stdtr(nu + 1.0, (y - rho * x) / scale)
    return (1.0 - u) * (conditional @ weights)


def hot_dry_probability(family, params, u, v):
    u, v = np.asarray(u, dtype="float64"), np.asarray(v, dtype="float64")
    out = np.full(u.shape, np.nan)
    valid = np.isfinite(u) & np.isfinite(v)
    a, b = clip_unit(u[valid]), clip_unit(v[valid])
    if family == "gaussian":
        rho = params["rho"]
        out[valid] = bivariate_normal_cdf(-special.ndtri(a), special.ndtri(b), -rho)
    elif family == "frank":
        theta = params["theta"]
        if abs(theta) < FRANK_INDEPENDENCE:
            out[valid] = (1.0 - a) * b
        else:
            joint = -np.log1p(np.expm1(-theta * a) * np.expm1(-theta * b) / np.expm1(-theta)) / theta
            out[valid] = b - joint
    elif family == "rotated_gumbel":
        theta = params["theta"]
        w = (-np.log(a)) ** theta + (-np.log(clip_unit(1.0 - b))) ** theta
        out[valid] = b - a + np.exp(-(w ** (1.0 / theta)))
    elif family == "student_t":
        out[valid] = student_joint(a, b, params["rho"], params["nu"])
    else:
        raise ValueError(f"unknown copula family: {family}")
    return np.clip(out, 0.0, 1.0)


def gringorten_reference(sample):
    ordered = np.sort(sample)
    size = ordered.size
    positions = (np.arange(1, size + 1) - 0.44) / (size + 0.12)
    values, inverse = np.unique(ordered, return_inverse=True)
    return values, np.bincount(inverse, weights=positions) / np.bincount(inverse)


def calendar_day_scdhi(u_pool, v_pool, u_target, v_target):
    keep = np.isfinite(u_pool) & np.isfinite(v_pool)
    u_pool, v_pool = u_pool[keep], v_pool[keep]
    fits = fit_copulas(u_pool, v_pool)
    family = select_family(fits)
    params = fits[family]["params"]
    values, positions = gringorten_reference(hot_dry_probability(family, params, u_pool, v_pool))
    probability = hot_dry_probability(family, params, u_target, v_target)
    index = dryness.to_normal(np.interp(probability, values, positions))
    record = {
        "family": family,
        "params": params,
        "aic": {name: fits[name]["aic"] for name in FAMILIES},
        "n": int(u_pool.size),
    }
    return index, record


def scdhi_series(heat, wetness, pools, targets, mapper=map):
    u = clip_unit(special.ndtr(np.asarray(heat, dtype="float64")))
    v = clip_unit(special.ndtr(np.asarray(wetness, dtype="float64")))
    jobs = ([u[p] for p in pools], [v[p] for p in pools], [u[t] for t in targets], [v[t] for t in targets])
    out = np.full(u.shape, np.nan)
    records = []
    for target, (index, record) in zip(targets, mapper(calendar_day_scdhi, *jobs)):
        out[target] = index
        records.append(record)
    return out, records


def family_summary(records):
    summary = {}
    for family in FAMILIES:
        chosen = [r["params"] for r in records if r["family"] == family]
        summary[family] = {"days": len(chosen)}
        if chosen:
            for name in chosen[0]:
                summary[family][f"median_{name}"] = float(np.median([p[name] for p in chosen]))
    return summary
