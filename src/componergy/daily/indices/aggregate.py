from pathlib import Path

import numpy as np
import pandas as pd

from componergy.daily import config

START = "1951-01-01"
END = config.HOLDOUT_END
N_CALENDAR_DAYS = 365
SOLAR_CONSTANT = 0.0820
RA_TO_MM = 0.408
HARGREAVES_COEFFICIENT = 0.0023
HARGREAVES_OFFSET = 17.8
CELL_CHUNK = 500
SERIES_MAPS = {"primary": ("W_H", "W_D"), "RW1": ("RW1", "RW1"), "RW2": ("RW2", "RW2"), "RW3": ("RW3", None)}


def daily_dates(start=START, end=END):
    return pd.date_range(start, end, freq="D")


def month_list(dates):
    return sorted(set(zip(dates.year.tolist(), dates.month.tolist())))


def calendar_day(dates):
    dates = pd.DatetimeIndex(dates)
    day = np.asarray(dates.dayofyear, dtype=int)
    return day - (np.asarray(dates.is_leap_year, dtype=bool) & (day >= 60)).astype(int)


def baseline_mask(dates, first=config.BASELINE_START_YEAR, last=config.BASELINE_END_YEAR):
    years = np.asarray(pd.DatetimeIndex(dates).year)
    return (years >= first) & (years <= last)


def calendar_pools(dates, first=config.BASELINE_START_YEAR, last=config.BASELINE_END_YEAR, window=config.CLIM_WINDOW_DAYS):
    days = calendar_day(dates)
    base = baseline_mask(dates, first, last)
    pools = []
    for day in range(1, N_CALENDAR_DAYS + 1):
        distance = np.abs(days - day)
        distance = np.minimum(distance, N_CALENDAR_DAYS - distance)
        pools.append(np.flatnonzero(base & (distance <= window)))
    return pools


def same_day_pools(dates, first=config.BASELINE_START_YEAR, last=config.BASELINE_END_YEAR):
    dates = pd.DatetimeIndex(dates)
    days = calendar_day(dates)
    leap_day = (np.asarray(dates.month) == 2) & (np.asarray(dates.day) == 29)
    base = baseline_mask(dates, first, last) & ~leap_day
    return [np.flatnonzero(base & (days == day)) for day in range(1, N_CALENDAR_DAYS + 1)]


def calendar_targets(dates):
    days = calendar_day(dates)
    return [np.flatnonzero(days == day) for day in range(1, N_CALENDAR_DAYS + 1)]


def calendar_zscore(values, pools, targets):
    values = np.asarray(values, dtype="float64")
    score = np.full(values.shape, np.nan)
    mean = np.full(N_CALENDAR_DAYS, np.nan)
    sd = np.full(N_CALENDAR_DAYS, np.nan)
    count = np.zeros(N_CALENDAR_DAYS, dtype=int)
    for index, (pool, target) in enumerate(zip(pools, targets)):
        sample = values[pool]
        sample = sample[np.isfinite(sample)]
        count[index] = sample.size
        mean[index] = sample.mean()
        sd[index] = sample.std(ddof=1)
        score[target] = (values[target] - mean[index]) / sd[index]
    return score, {"mean": mean, "sd": sd, "n": count}


def extraterrestrial_radiation(lat_deg, day_of_year):
    phi = np.radians(np.asarray(lat_deg, dtype="float64"))
    angle = 2.0 * np.pi * np.asarray(day_of_year, dtype="float64") / 365.0
    inverse_distance = 1.0 + 0.033 * np.cos(angle)
    declination = 0.409 * np.sin(angle - 1.39)
    sunset = np.arccos(np.clip(-np.tan(phi) * np.tan(declination), -1.0, 1.0))
    geometry = sunset * np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.sin(sunset)
    return 24.0 * 60.0 / np.pi * SOLAR_CONSTANT * inverse_distance * geometry


def unfloored_pet(tmax, tmin, ra):
    mean = (tmax + tmin) / 2.0
    spread = np.sqrt(np.maximum(tmax - tmin, 0.0))
    return HARGREAVES_COEFFICIENT * (RA_TO_MM * ra) * (mean + HARGREAVES_OFFSET) * spread


def hargreaves_pet(tmax, tmin, ra):
    return np.maximum(unfloored_pet(tmax, tmin, ra), 0.0)


def weighted_series(field, weights):
    support = weights > 0
    return field[:, support] @ weights[support]


def aggregate_block(tmax, tmin, prcp, ra, maps):
    raw = unfloored_pet(tmax, tmin, ra)
    pet = np.maximum(raw, 0.0)
    balance = prcp - pet
    series = {}
    for label, (heat, dry) in SERIES_MAPS.items():
        series[(label, "H1")] = weighted_series(tmax, maps[heat])
        series[(label, "H2")] = weighted_series(tmin, maps[heat])
        if dry is not None:
            series[(label, "P_D")] = weighted_series(prcp, maps[dry])
            series[(label, "WB_D")] = weighted_series(balance, maps[dry])
    return series, pet, balance, int((raw < 0).sum())


class CellStore:
    def __init__(self, directory, n_cells, chunk=CELL_CHUNK):
        self.directory = Path(directory)
        self.slices = [slice(start, min(start + chunk, n_cells)) for start in range(0, n_cells, chunk)]

    def path(self, name, index):
        return self.directory / f"{name}_{index:03d}.bin"

    def width(self, index):
        return self.slices[index].stop - self.slices[index].start

    def append(self, name, values):
        for index, part in enumerate(self.slices):
            with open(self.path(name, index), "ab") as handle:
                np.ascontiguousarray(values[:, part], dtype="float64").tofile(handle)


def read_cells(path, width):
    return np.fromfile(path, dtype="float64").reshape(-1, width)


def aggregate_record(months, open_month, land, lat, maps, store=None, report_every=120):
    cell_lat = np.repeat(np.asarray(lat, dtype="float64")[:, None], land.shape[1], axis=1)[land]
    land_maps = {name: np.asarray(values, dtype="float64")[land] for name, values in maps.items()}
    dry_cells = land_maps["W_D"] > 0
    pieces = {}
    dates = []
    stats = {
        "n_cell_days": 0,
        "n_tmax_below_tmin": 0,
        "n_tmax_below_tmin_wd": 0,
        "n_pet_negative": 0,
        "n_pet_floored": 0,
        "min_pet": np.inf,
        "n_missing_land_values": 0,
        "units": {"tmax": set(), "tmin": set(), "prcp": set()},
    }
    for number, (year, month) in enumerate(months):
        fields = {}
        for name in ("tmax", "tmin", "prcp"):
            data = open_month(year, month, name)
            stats["units"][name].add(str(data.attrs.get("units")))
            fields[name] = data.values[:, land].astype("float64")
            if name == "tmax":
                times = pd.DatetimeIndex(data["time"].values).normalize()
        dates.append(times)
        ra = extraterrestrial_radiation(cell_lat[None, :], np.asarray(times.dayofyear)[:, None])
        series, pet, balance, floored = aggregate_block(fields["tmax"], fields["tmin"], fields["prcp"], ra, land_maps)
        for key, values in series.items():
            pieces.setdefault(key, []).append(values)
        inverted = fields["tmax"] < fields["tmin"]
        stats["n_cell_days"] += inverted.size
        stats["n_tmax_below_tmin"] += int(inverted.sum())
        stats["n_tmax_below_tmin_wd"] += int(inverted[:, dry_cells].sum())
        stats["n_pet_negative"] += int((pet < 0).sum())
        stats["n_pet_floored"] += floored
        stats["min_pet"] = min(stats["min_pet"], float(np.nanmin(pet)))
        stats["n_missing_land_values"] += int(sum(np.isnan(f).sum() for f in fields.values()))
        if store is not None:
            store.append("p", fields["prcp"][:, dry_cells])
            store.append("wb", balance[:, dry_cells])
        if report_every and (number + 1) % report_every == 0:
            print(f"[aggregate] {number + 1}/{len(months)} months", flush=True)
    index = dates[0].append(dates[1:])
    stats["units"] = {name: sorted(values) for name, values in stats["units"].items()}
    frames = {}
    for (label, name), parts in pieces.items():
        frames.setdefault(label, {})[name] = np.concatenate(parts)
    return index, frames, stats
