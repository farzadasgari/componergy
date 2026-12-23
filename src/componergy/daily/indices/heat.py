import numpy as np

from componergy.daily import config
from componergy.daily.indices import aggregate


def cooling_degrees(h1, h2, base):
    return np.maximum((np.asarray(h1) + np.asarray(h2)) / 2.0 - base, 0.0)


def three_day_mean(h1):
    h1 = np.asarray(h1, dtype="float64")
    out = np.full(h1.shape, np.nan)
    out[2:] = (h1[2:] + h1[1:-1] + h1[:-2]) / 3.0
    return out


def heat_indices(h1, h2, pools, targets):
    standardized, params = aggregate.calendar_zscore(h1, pools, targets)
    columns = {
        "H1": np.asarray(h1, dtype="float64"),
        "H2": np.asarray(h2, dtype="float64"),
        "H3": cooling_degrees(h1, h2, config.CDD_BASE_C),
        "H4": three_day_mean(h1),
        "H5": standardized,
        "H3_194": cooling_degrees(h1, h2, config.CDD_BASE_SENSITIVITY_C),
    }
    return columns, params
