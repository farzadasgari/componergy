import argparse
import time

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, Wedge

from componergy.daily import config
from componergy.daily import supplement_data as data
from componergy.daily.plotting import (
    ANOM, AXIS, COLORS, DASHES, DRY, GRID, HOT, INK, MONTHS, MUTED, SHADE, SMALL, TO_ALBERS, Normalize, Page, climate_regions,
    cut, draw_grid, frame_map, heat_map, state_outline, styled, text_on,
)
from componergy.figures.trend_stats import compute_linear_trend_with_ci
from scripts.daily.run_paper_figures import finish

INDICES = ("STI", "SAPEI", "SCDHI")
SIGN = {"STI": 1, "SAPEI": -1, "SCDHI": -1, "Demand": 1}
HOT_SIDE, COLD_SIDE = "#CF1160", "#1489CC"
SOURCE_STYLE = {
    "Fossil": (COLORS["gas"], "-"),
    "Hydro": (COLORS["hydro"], "-"),
    "Solar": (COLORS["solar"], "-"),
    "Wind": (COLORS["wind"], "-"),
    "Nuclear": (COLORS["steady"], (0, (5, 1, 1, 1))),
    "Other Renewable": (COLORS["steady"], (0, (2.2, 1.2))),
}
SOURCE_LABELS = {"Fossil": "Fossil", "Hydro": "Hydro", "Solar": "Solar", "Wind": "Wind", "Nuclear": "Nuclear", "Other Renewable": "Other renewable"}
MONTH_LABEL = "Difference from normal\nmonths (s.d.)"
CODE_SPOTS = {"North Coast": (-124.15, 39.35), "Central Coast": (-121.75, 35.75), "South Coast": (-117.4, 32.6), "Northeast": (-120.62, 41.1), "Southern Interior": (-116.85, 33.42)}
SECTORS = {
    "Residential": "Residential",
    "Commercial": "Commercial",
    "Industrial": "Industrial",
    "Ag With Water Pump": "Agriculture and\nwater pumping",
    "TCU": "TCU",
    "Mining": "Mining",
    "Streetlighting": "Street lighting",
}
RING_START, RING_WIDTH, RING_GAP, RING_POWER, RING_OPENING = 0.80, 0.55, 0.12, 0.85, 62
CHANCE = 0.10
FALL_MARK = -0.15


def widest(*pairs):
    gaps = []
    for drawn, stored in pairs:
        drawn, stored = np.ma.filled(np.ma.asarray(drawn, dtype=float), np.nan).ravel(), np.asarray(stored, dtype=float).ravel()
        if drawn.shape != stored.shape or not np.array_equal(np.isnan(drawn), np.isnan(stored)):
            raise ValueError("the drawn and the stored values do not match")
        gaps.append(np.nanmax(np.abs(drawn - stored)))
    return float(max(gaps))


def years_of(months):
    months = pd.DatetimeIndex(months)
    return months.year + (months.month - 0.5) / 12


def signal_panel(axis, years, values, sign):
    warm = values * sign > 0
    bars = axis.vlines(years, 0, values, colors=np.where(warm, HOT_SIDE, COLD_SIDE), linewidth=0.45, alpha=0.75)
    mean = pd.Series(values).rolling(12, center=True, min_periods=12).mean()
    axis.plot(years, mean, color="white", linewidth=2.2)
    axis.plot(years, mean, color=INK, linewidth=1.1)
    axis.axhline(0, color=AXIS, linewidth=0.6)
    axis.set_xlim(1950, 2027.5)
    axis.set_ylim(-2.6, 2.6)
    axis.set_yticks([-2, 0, 2], ["−2", "0", "2"])
    axis.spines["bottom"].set_visible(False)
    axis.set_xticks([])
    return np.array([line[1, 1] for line in bars.get_segments()])


def figure_si3():
    signals, cells = data.old("signals", parse_dates=["time"]), data.monthly("cells")
    trends = data.old("trends")
    page, outline, pairs = Page(164), state_outline(), []
    maps = {
        "STI": (HOT, Normalize(0.08, 0.22), [0.08, 0.15, 0.22], ["0.08", "0.15", "0.22"], "Warming per decade"),
        "SAPEI": (DRY, Normalize(0, 0.12), [0, 0.06, 0.12], ["0", "0.06", "0.12"], "Drying per decade"),
        "SCDHI": (cut(ANOM, 0, 0.2), Normalize(0, 0.2), [0, 0.1, 0.2], ["0", "0.1", "0.2"], "Fall in SCDHI per decade"),
    }
    for i, name in enumerate(INDICES):
        top = 13 + 51 * i
        series = signals.set_index("time")[f"{name}_z"].dropna()
        years = years_of(series.index)
        axis = page.axes(14, top, 104, 32)
        pairs.append((signal_panel(axis, years, series.to_numpy(), SIGN[name]), series))
        fitted, _ = compute_linear_trend_with_ci(series)
        axis.plot(years, fitted, color="white", linewidth=2.4)
        axis.plot(years, fitted, color=INK, linewidth=1.2, linestyle=DASHES)
        axis.set_ylabel(name)
        below = page.axes(14, top + 33, 104, 10)
        below.fill_between(years_of(cells["month"]), 0, cells[name] * 100, color="#A9AFBF", linewidth=0)
        below.set_xlim(1950, 2027.5)
        below.set_ylim(0, 100)
        below.set_yticks([0, 100])
        below.set_xticks(range(1960, 2030, 10), range(1960, 2030, 10) if i == 2 else [])
        below.set_ylabel("Cells (%)", fontsize=SMALL)
        cmap, norm, ticks, labels, title = maps[name]
        slope, inside = f"{name}_slope_per_decade", trends[f"{name}_q_value"].notna()
        table = trends[inside].rename(columns={"lat": "latitude", "lon": "longitude"})
        table = table.assign(drawn=table[slope] * SIGN[name])
        mesh = draw_grid(page.axes(124, top - 1, 38, 44), table, "drawn", cmap, norm, outline)
        stored = table.pivot(index="latitude", columns="longitude", values=slope)
        pairs.append((mesh.get_array() * SIGN[name], stored))
        page.bar((164, top + 1, 2.6, 40), cmap, norm, ticks, labels, title, table["drawn"], f"Supplementary Fig. 3{'def'[i]}, {title}")
        page.letter(2, top - 1.5, "abc"[i])
        page.letter(121, top - 1.5, "def"[i])
    handles = [
        Line2D([], [], color=HOT_SIDE, linewidth=3, label="Hotter or drier"),
        Line2D([], [], color=COLD_SIDE, linewidth=3, label="Cooler or wetter"),
        Line2D([], [], color=INK, linewidth=1.1, label="12-month mean"),
        Line2D([], [], color=INK, linewidth=1.2, linestyle=DASHES, label="Trend"),
        Patch(color="#A9AFBF", linewidth=0, label="Share of cells"),
    ]
    page.figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(12 / 180, 1 - 1 / page.height), ncols=5, frameon=False, handlelength=1.4, handletextpad=0.5, columnspacing=1.2)
    page.largest = max(widest(*pairs), data.cells_gap(cells))
    return page


def place_by_year(stored, column, title, letter_name):
    table = data.old(stored)
    page, norm, pairs, drawn = Page(75), Normalize(-1, 1), [], []
    for i, name in enumerate(INDICES):
        wide = table[table["Index"] == name].pivot(index=column, columns="year", values="value")
        if column == "lon":
            wide = wide.T
        values = wide * SIGN[name]
        drawn.append(values.to_numpy().ravel())
        step = np.diff(wide.index).mean() / 2
        across = np.diff(wide.columns).mean() / 2
        rows = np.append(wide.index - step, wide.index[-1] + step)
        columns = np.append(wide.columns - across, wide.columns[-1] + across)
        axis = page.axes(15 + 50 * i, 6, 46, 58)
        mesh = heat_map(axis, values, ANOM, norm, columns, rows)
        pairs.append((mesh.get_array() * SIGN[name], wide))
        axis.tick_params(length=2.5)
        if column == "lat":
            axis.set_xticks(range(1960, 2030, 20))
            axis.set_yticks([34, 36, 38, 40], [f"{v}°N" for v in (34, 36, 38, 40)] if i == 0 else [])
            axis.set_xlabel(f"Year, {name}")
        else:
            axis.invert_yaxis()
            axis.set_xticks([-124, -120, -116], ["124°W", "120°W", "116°W"])
            axis.set_yticks(range(1960, 2030, 10), range(1960, 2030, 10) if i == 0 else [])
            axis.set_xlabel(f"Longitude, {name}")
        page.letter(13 + 50 * i if i else 2, 4.5, "abc"[i])
    page.bar((164, 6, 2.6, 58), ANOM, norm, [-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "+0.5", "+1"], title, np.concatenate(drawn), f"{letter_name}, {title}", 4)
    page.largest = widest(*pairs)
    return page


def figure_si4():
    return place_by_year("lat", "lat", "STI, −SAPEI and −SCDHI", "Supplementary Fig. 4")


def figure_si5():
    return place_by_year("lon", "lon", "STI, −SAPEI and −SCDHI", "Supplementary Fig. 5")


def figure_si6():
    table = data.old("sites").dropna(subset=["STI", "SAPEI", "SCDHI"])
    page, norm, cmap, pairs = Page(124), Normalize(-2, 2), ANOM.reversed(), []
    for i, name in enumerate(table["Site"].unique()):
        row, column = divmod(i, 3)
        part = table[table["Site"] == name]
        part = part.iloc[np.argsort(part["SCDHI"].abs().to_numpy(), kind="stable")]
        strong = part["SCDHI"].abs() >= norm.vmax
        axis = page.axes(13 + 50 * column, 6 + 56 * row, 46, 50)
        axis.axhline(0, color=GRID, linewidth=0.8, zorder=0)
        axis.axvline(0, ymax=0.83, color=GRID, linewidth=0.8, zorder=0)
        dots = axis.scatter(part["STI"], part["SAPEI"], c=part["SCDHI"], cmap=cmap, norm=norm, s=2.5 + 6 * part["SCDHI"].abs(), linewidth=np.where(strong, 0.4, 0.15), edgecolor=np.where(strong, INK, AXIS))
        pairs += [(dots.get_offsets(), part[["STI", "SAPEI"]]), (dots.get_array(), part["SCDHI"])]
        axis.set_xlim(-4.3, 4.3)
        axis.set_ylim(-3, 4.1)
        axis.set_xticks([-4, -2, 0, 2, 4], ["−4", "−2", "0", "2", "4"] if row else [])
        axis.set_yticks([-2, 0, 2, 4], ["−2", "0", "2", "4"] if column == 0 else [])
        axis.text(0.5, 0.985, name.replace(" (", "\n("), transform=axis.transAxes, ha="center", va="top")
        axis.text(0.02, 0.985, "abcdef"[i], transform=axis.transAxes, weight="bold", fontsize=11, va="top")
        if row:
            axis.set_xlabel("STI")
        if column == 0:
            axis.set_ylabel("SAPEI")
    bar = page.bar((164, 6, 2.6, 106), cmap, norm, [-2, -1, 0, 1, 2], ["−2", "−1", "0", "+1", "+2"], "SCDHI (low means hot and dry)", table["SCDHI"], "Supplementary Fig. 6, SCDHI")
    bar.ax.invert_yaxis()
    page.largest = widest(*pairs)
    return page


def shade_compound(axis, table):
    years = years_of(table["month"])
    for year in years[table["Compound"].to_numpy() == 1]:
        axis.axvspan(year - 1 / 24, year + 1 / 24, color=SHADE, linewidth=0, zorder=0)
    axis.set_xlim(2001, 2025.75)
    axis.set_xticks(range(2005, 2030, 5))
    return years


def month_bar(axis, x, value, event, width):
    look = MONTHS[event]
    bar = axis.bar(x, value, width=width, facecolor=look["color"], edgecolor="white" if event != "Drought" else INK, hatch=look["hatch"], linewidth=0)
    axis.bar(x, value, width=width, facecolor="none", edgecolor=INK, linewidth=0.6)
    return bar[0].get_height()


def month_key(page, left, top, counts=None):
    handles = [Patch(facecolor=look["color"], edgecolor="white" if event != "Drought" else INK, hatch=look["hatch"], linewidth=0, label=look["label"] + (f" ({counts[event]})" if counts else "")) for event, look in MONTHS.items()]
    page.figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(left / 180, 1 - top / page.height), ncols=3, frameon=False, handlelength=1.6, handletextpad=0.5, columnspacing=1.4)


def generation():
    table = data.monthly("mix")
    stored = data.old("generation").query("Mode == 'adjusted_share'").set_index(["Source", "Event"])
    return table, stored


def figure_si7():
    table, stored = generation()
    page, pairs = Page(136), []
    axis = page.axes(13, 6, 137, 64)
    years = shade_compound(axis, table)
    ends = {}
    for name, (color, dashes) in SOURCE_STYLE.items():
        if name in ("Solar", "Wind"):
            axis.plot(years, table[name], color=MUTED, linewidth=2.3)
        axis.plot(years, table[name], color=color, linewidth=1.5, linestyle=dashes)
        ends[name] = table[name].iloc[-1]
    height = None
    for name in sorted(ends, key=ends.get):
        height = ends[name] if height is None else max(ends[name], height + 4.2)
        axis.plot([years[-1] + 0.1, 2026.5], [ends[name], height], color=AXIS, linewidth=0.5, clip_on=False)
        axis.text(2026.65, height, SOURCE_LABELS[name], va="center")
    axis.set_ylim(0, 72)
    axis.set_yticks(range(0, 80, 20))
    axis.set_ylabel("Share of generation (%)")
    below = page.axes(20, 88, 157, 42)
    below.axhline(0, color=INK, linewidth=0.8)
    below.grid(axis="y", color=GRID, linewidth=0.6)
    below.set_axisbelow(True)
    counts = {event: int(stored.loc[("Fossil", event), "N_event"]) for event in MONTHS}
    for i, name in enumerate(SOURCE_STYLE):
        for j, event in enumerate(MONTHS):
            value = stored.loc[(name, event), "Delta_z"]
            pairs.append(([month_bar(below, i + 0.27 * (j - 1), value, event, 0.25)], [value]))
    below.set_xticks(range(len(SOURCE_STYLE)), SOURCE_LABELS.values())
    below.tick_params(axis="x", length=0)
    below.spines["bottom"].set_visible(False)
    below.set_ylim(-0.95, 0.95)
    below.set_yticks([-0.8, -0.4, 0, 0.4, 0.8], ["−0.8", "−0.4", "0", "+0.4", "+0.8"])
    below.set_ylabel(MONTH_LABEL)
    month_key(page, 60, 80.5, counts)
    page.letter(2, 4.5, "a")
    page.letter(2, 85.5, "b")
    page.largest = max(widest(*pairs), data.mix_gap(table))
    return page


def figure_si8():
    table, stored = generation()
    page, pairs = Page(115), []
    for row, name in enumerate(("Fossil", "Hydro")):
        top = 6 + 57 * row
        axis = page.axes(14, top, 100, 46)
        years = shade_compound(axis, table)
        axis.plot(years, table[name], color=SOURCE_STYLE[name][0], linewidth=1.6)
        fitted, _ = compute_linear_trend_with_ci(table.set_index("month")[name])
        axis.plot(years, fitted, color="white", linewidth=2.6)
        axis.plot(years, fitted, color=INK, linewidth=1.2, linestyle=DASHES)
        axis.set_ylabel(f"{'Fossil' if row == 0 else 'Hydropower'} share (%)")
        axis.set_ylim((20, 72) if row == 0 else (0, 35))
        side = page.axes(136, top, 42, 46)
        side.axhline(0, color=INK, linewidth=0.8)
        side.grid(axis="y", color=GRID, linewidth=0.6)
        side.set_axisbelow(True)
        for j, event in enumerate(MONTHS):
            value = stored.loc[(name, event), "Delta_z"]
            pairs.append(([month_bar(side, j, value, event, 0.62)], [value]))
        side.set_xticks(range(3), [look["label"] for look in MONTHS.values()])
        side.tick_params(axis="x", length=0)
        side.set_xlim(-0.5, 2.5)
        side.set_ylim((0, 0.9) if row == 0 else (-0.9, 0))
        side.set_yticks([0, 0.4, 0.8] if row == 0 else [-0.8, -0.4, 0], ["0", "+0.4", "+0.8"] if row == 0 else ["−0.8", "−0.4", "0"])
        if row:
            side.spines["bottom"].set_visible(False)
        side.set_ylabel(MONTH_LABEL)
        page.letter(2, top - 1.5, "ac"[row])
        page.letter(122, top - 1.5, "bd"[row])
    page.largest = max(widest(*pairs), data.mix_gap(table))
    return page


def region_map(axis, regions, values, sure, codes, cmap, norm, outline, label):
    fills = [cmap(norm(values[name])) for name in regions.index]
    regions.plot(ax=axis, color=fills, edgecolor="white", linewidth=0.7)
    chosen = regions[regions.index.isin(sure)]
    frame_map(axis, outline)
    if len(chosen):
        chosen.boundary.plot(ax=axis, color=INK, linewidth=1.4, zorder=7)
    for name, fill in zip(regions.index, fills):
        if name in CODE_SPOTS:
            x, y = TO_ALBERS.transform(*CODE_SPOTS[name])
        else:
            spot = regions.geometry[name].representative_point()
            x, y = spot.x, spot.y
        offshore = name in ("North Coast", "Central Coast", "South Coast")
        axis.text(x, y, codes[name], ha="right" if offshore else "center", va="center", fontsize=SMALL, color=INK if offshore else text_on(fill), zorder=8, clip_on=False)
    axis.text(0.47, 0.97, label, transform=axis.transAxes, va="top")


def figure_si9():
    table = data.old("regions")
    codes = data.old("codes").set_index("Region")["Abbreviation"]
    regions, outline = climate_regions().loc[sorted(codes.index)], state_outline()
    share, size = table.pivot(index="Region", columns="Event", values="Delta_pct"), table.pivot(index="Region", columns="Event", values="Delta_z")
    sure = table.pivot(index="Region", columns="Event", values="q_value") < 0.05
    page, pairs = Page(135), []
    norm, small = Normalize(-3, 5), Normalize(-0.5, 1)
    cmap, tint = cut(ANOM, -3, 5), cut(ANOM, -0.5, 1)
    for i, (event, look) in enumerate(MONTHS.items()):
        region_map(page.axes(7 + 52 * i, 3, 48, 55), regions, share[event], sure.index[sure[event]], codes, cmap, norm, outline, look["label"])
        page.letter(2 + 52 * i, 5, "abc"[i])
    page.bar((163, 8, 2.6, 46), cmap, norm, [-2, 0, 2, 4], ["−2", "0", "+2", "+4"], "Change in demand (%)", share, "Supplementary Fig. 9a–c, change in demand (%)", 4)
    axis = page.axes(46, 65, 84, 62)
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for i, event in enumerate(MONTHS):
        values = size[event].loc[regions.index]
        dots = axis.scatter(np.full(len(values), i), range(len(values)), s=150 * values.abs(), c=values, cmap=tint, norm=small, edgecolor=np.where(sure[event].loc[regions.index], INK, AXIS), linewidth=np.where(sure[event].loc[regions.index], 1.4, 0.4), zorder=3)
        for row in np.flatnonzero(values <= FALL_MARK):
            axis.plot([i - 0.02, i + 0.02], [row, row], color=INK, linewidth=0.9, zorder=4)
        pairs += [(dots.get_array(), values), (dots.get_sizes() / 150, values.abs())]
    axis.set_yticks(range(len(regions)), [f"{name} ({codes[name]})" for name in regions.index])
    axis.set_xticks(range(3), [look["label"] for look in MONTHS.values()])
    axis.set_xlim(-0.5, 2.5)
    axis.set_ylim(len(regions) - 0.4, -0.6)
    axis.tick_params(length=0)
    key = page.axes(133, 72, 26, 46)
    key.set_xlim(0, 26)
    key.set_ylim(46, 0)
    key.set_axis_off()
    for y, value in zip((5, 13, 22), (0.25, 0.5, 1)):
        key.scatter([5], [y], s=150 * value, facecolor="none", edgecolor=AXIS, linewidth=0.7)
        key.text(11, y, f"{value:g} s.d.", va="center")
    key.scatter([5], [35], s=75, facecolor="none", edgecolor=INK, linewidth=1.4)
    key.text(11, 35, "q < 0.05", va="center")
    page.bar((163, 68, 2.6, 54), tint, small, [-0.5, 0, 0.5, 1], ["−0.5", "0", "+0.5", "+1"], "Change in demand (s.d.)", size, "Supplementary Fig. 9d, change in demand (s.d.)", 4)
    page.letter(2, 64, "d")
    page.largest = widest(*pairs)
    return page


def figure_si10():
    table = data.monthly("regions")
    names = list(dict.fromkeys(table["region"]))
    page, norm, drawn, pairs = Page(188), Normalize(-2, 2), [], []
    for i, name in enumerate(("STI", "SAPEI", "SCDHI", "Demand")):
        wide = table[table["series"] == name].pivot(index="region", columns="month", values="value").loc[names]
        values = wide * SIGN[name]
        drawn.append(values.to_numpy().ravel())
        years = years_of(wide.columns)
        top = 6 + 44.5 * i
        axis = page.axes(37, top, 122, 39)
        mesh = heat_map(axis, values, ANOM, norm, np.append(years - 1 / 24, years[-1] + 1 / 24))
        pairs.append((mesh.get_array() * SIGN[name], wide))
        axis.set_ylim(len(names), 0)
        axis.set_yticks(np.arange(len(names)) + 0.5, names, fontsize=SMALL)
        axis.set_xticks(range(2010, 2026, 5), range(2010, 2026, 5) if i == 3 else [])
        axis.tick_params(axis="x", length=2.5)
        page.letter(2, top + 1.5, "abcd"[i])
        page.text(5, top + 19.5, name, rotation=90, ha="center", va="center")
    page.bar((163, 6, 2.6, 172.5), ANOM, norm, [-2, -1, 0, 1, 2], ["−2", "−1", "0", "+1", "+2"], "STI, −SAPEI, −SCDHI and electricity demand (standardized)", np.concatenate(drawn), "Supplementary Fig. 10, standardized anomaly", 4)
    page.largest = max(widest(*pairs), data.regions_gap(table))
    return page


def ring_panel(page, table, cmap, norm):
    axis = page.axes(1, 5, 92, 78.2)
    axis.set_aspect("equal")
    axis.set_xlim(-3.75, 3.75)
    axis.set_ylim(-3.42, 2.95)
    axis.set_axis_off()
    limit = np.quantile(table["Delta_GWh"].abs(), 0.95)
    step = (360 - RING_OPENING) / len(SECTORS)
    drawn, stored = [], []
    for j, (event, look) in enumerate(MONTHS.items()):
        inner = RING_START + j * (RING_WIDTH + RING_GAP)
        axis.add_patch(Wedge((0, 0), inner, 90 + RING_OPENING / 2, 90 - RING_OPENING / 2, width=0.012, color=AXIS, linewidth=0))
        axis.text(0, inner + RING_WIDTH / 2, look["label"], ha="center", va="center")
        for i, sector in enumerate(SECTORS):
            row = table.loc[(event, sector)]
            end = 90 - RING_OPENING / 2 - i * step
            thickness = min(abs(row["Delta_GWh"]) / limit, 1) ** RING_POWER * RING_WIDTH
            weak = row["p_exact"] < 0.05 <= row["q_value"]
            axis.add_patch(Wedge((0, 0), inner + thickness, end - step + 3, end - 3, width=thickness, facecolor=cmap(norm(row["Delta_z"])), edgecolor=INK if weak else AXIS, linewidth=1.3 if weak else 0.4, linestyle=DASHES if weak else "-", zorder=3))
            drawn.append((thickness / RING_WIDTH) ** (1 / RING_POWER) * limit)
            stored.append(min(abs(row["Delta_GWh"]), limit))
    outer = RING_START + 3 * RING_WIDTH + 2 * RING_GAP
    for i, name in enumerate(SECTORS.values()):
        angle = np.deg2rad(90 - RING_OPENING / 2 - (i + 0.5) * step)
        x, y = np.cos(angle), np.sin(angle)
        axis.text(x * (outer + 0.12), y * (outer + 0.12), name, ha="center" if abs(x) < 0.35 else "left" if x > 0 else "right", va="center" if abs(x) >= 0.35 else "top")
    return limit, (drawn, stored)


def ring_key(page, limit):
    axis = page.axes(6, 86, 94, 15)
    axis.set_xlim(0, 94)
    axis.set_ylim(0, 15)
    axis.set_axis_off()
    scale = 92 / 7.5
    axis.text(0, 13, "Thickness, change in GWh", va="center")
    axis.add_patch(Rectangle((60, 0.8), 6, 4.4, facecolor="none", edgecolor=INK, linewidth=1.3, linestyle=DASHES))
    axis.text(68, 3, "p < 0.05, not\ncorrected", va="center")
    for x, value in zip((0, 17, 36), (25, 100, limit)):
        axis.bar(x + 2, min(value / limit, 1) ** RING_POWER * RING_WIDTH * scale, width=4, bottom=0.5, color=MUTED)
        axis.text(x + 5.5, 3, f"{value:.0f}" + (" or more" if value == limit else ""), va="center")


def interval_panel(axis, table):
    pairs = []
    for i, sector in enumerate(SECTORS):
        if i % 2 == 0:
            axis.axhspan(i - 0.5, i + 0.5, color="#F3F4F8", linewidth=0, zorder=0)
        for j, (event, look) in enumerate(MONTHS.items()):
            row = table.loc[(event, sector)]
            low, high = (100 * row[f"CI_{side}_native"] / row["Baseline_mean"] for side in ("lo", "hi"))
            y = i + 0.26 * (j - 1)
            axis.hlines(y, low, high, color=look["color"], linewidth=1.6, zorder=3)
            dot = axis.scatter(row["Delta_pct"], y, s=22, color=look["color"], edgecolor=INK, linewidth=0.6, marker=look["marker"], zorder=4)
            pairs.append((dot.get_offsets()[:, 0], [row["Delta_pct"]]))
            pairs.append(([100 * row["Delta_native"] / row["Baseline_mean"]], [row["Delta_pct"]]))
    axis.axvline(0, color=INK, linewidth=0.8, zorder=2)
    axis.set_yticks(range(len(SECTORS)), SECTORS.values())
    axis.tick_params(axis="y", length=0)
    axis.set_ylim(len(SECTORS) - 0.5, -0.5)
    axis.set_xticks([-10, -5, 0, 5], ["−10", "−5", "0", "+5"])
    axis.set_xlim(-10.2, 8)
    axis.set_xlabel("Change in demand (%)")
    return pairs


def figure_si11():
    table = data.old("sectors").set_index(["Event", "Sector"])
    page, norm, cmap = Page(104), Normalize(-0.75, 0.5), cut(ANOM, -0.75, 0.5)
    limit, rings = ring_panel(page, table, cmap, norm)
    ring_key(page, limit)
    page.bar((101, 14, 2.6, 62), cmap, norm, [-0.75, -0.5, -0.25, 0, 0.25, 0.5], ["−0.75", "−0.5", "−0.25", "0", "+0.25", "+0.5"], "Change in demand (s.d.)", table["Delta_z"], "Supplementary Fig. 11a, change in demand (s.d.)", 3)
    pairs = interval_panel(page.axes(145, 10, 33, 82), table)
    handles = [Line2D([], [], color=look["color"], linewidth=1.6, marker=look["marker"], markeredgecolor=INK, markeredgewidth=0.6, markersize=4.6, label=look["label"]) for look in MONTHS.values()]
    page.figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(125 / 180, 1 - 1 / page.height), ncols=3, frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=0.9)
    page.letter(2, 5, "a")
    page.letter(120, 5, "b")
    page.largest = widest(rings, *pairs)
    return page


def figure_si12():
    table = data.old("overlap")
    wide = table.pivot(index="Region", columns="Sector", values="Cooccurrence_Frequency")[["Residential", "Commercial", "Industrial", "Agricultural"]]
    page, norm, cmap = Page(80), Normalize(0, 0.3), cut(ANOM, 0, 0.3, CHANCE)
    axis = page.axes(34, 3, 122, 68)
    mesh = heat_map(axis, wide, cmap, norm, lines=0.8)
    for (row, column), value in np.ndenumerate(wide.to_numpy()):
        axis.text(column + 0.5, row + 0.5, f"{value:.2f}", ha="center", va="center", color=text_on(cmap(norm(value))))
    axis.set_ylim(len(wide), 0)
    axis.set_yticks(np.arange(len(wide)) + 0.5, wide.index)
    axis.set_xticks(np.arange(4) + 0.5, wide.columns)
    page.bar((160, 3, 2.6, 68), cmap, norm, [0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"], "Share of compound months", wide, "Supplementary Fig. 12, share of compound months")
    page.largest = widest((mesh.get_array(), wide), (mesh.get_array(), (table["N_concurrent"] / table["N_CDHE_months"]).groupby([table["Region"], table["Sector"]]).first().unstack()[wide.columns]))
    return page


FIGURES = dict(zip(config.F1_SUPPLEMENT_NAMES, (figure_si3, figure_si4, figure_si5, figure_si6, figure_si7, figure_si8, figure_si9, figure_si10, figure_si11, figure_si12)))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=tuple(FIGURES), default=list(FIGURES))
    options = parser.parse_args(argv)
    config.ensure_dirs()
    for name in options.only:
        started = time.monotonic()
        with styled():
            page = FIGURES[name]()
            finish(page, name, config.F1_SUPPLEMENT_LOG)
        print(f"[{time.monotonic() - started:5.1f} s] {name}: largest difference from the old numbers {page.largest:.2g}", flush=True)


if __name__ == "__main__":
    main()
