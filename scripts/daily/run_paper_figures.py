import argparse
import json
import time

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from componergy.daily import check_grey_colourblind, config, figure_data, supplement_source
from componergy.daily.data import atomic
from componergy.daily.figure_data import STATES, group_sources, stack_bands, trend_grid
from componergy.daily.plotting import (
    ANOM, AXIS, BATM, CHG, CLOSURE, COLORS, DASHES, DRY, GRID, HOT, IMPM, INK, LAND, LETTER, MARKERS, MUTED, NAMES, SHADE, SMALL,
    STACK, TEXT, TO_ALBERS, WARMTH, WETDRY, YEAR, Normalize, Page, climate_regions, draw_grid, frame_map, heat_map, number,
    pick_font, save, signed, state_outline, styled,
)
from scripts.daily import run_main_results, run_summer_2026

EVENTS = ("Heatwave", "Drought", "Compound")
EVENING = (config.EVENING_START_HOUR, config.EVENING_END_HOUR + 1)
YEARS = config.V26_YEARS
BUBBLE = 0.12
WET_MARK = -0.5
SUMMER_DAYS, SUMMER_GAP = 122, 5
STATE_LABELS = {"typical": "{year}, typical ({days} days)", "hot": "{year}, hot ({days} days)", "added": "{year}, added by heat"}
EXPECTED_CAPACITY = {("c", "gas"): 31.4, ("c", "batteries"): 0.2, ("d", "gas"): 31.7, ("d", "batteries"): 14.4}
EXPECTED_HOT_DAYS = (3.6, 9.1)
EXPECTED_EVENING = {"d": 6.2, "e": -0.6, "f": 0.03}
EXPECTED_CLOSURE = (-0.009, -0.008, -0.338, -0.393, -0.768, -1.137, 0.082, 0.002, 0.022)


def regional_values(column="Delta_pct"):
    return pd.read_csv(config.P1_REGIONAL_CSV).pivot(index="Region", columns="Event", values=column)


def require(found, expected, digits, what):
    if round(float(found), digits) != expected:
        raise ValueError(f"{what} is {found}, not {expected}")


def summer_colors():
    return {year: YEAR(i / (len(YEARS) - 1)) for i, year in enumerate(YEARS)}


def fleet_map(axis, table, letter, year, outline, regions):
    regions.plot(ax=axis, color=LAND, edgecolor="white", linewidth=0.8)
    axis.text(0.98, 0.97, f"End of {year}", transform=axis.transAxes, ha="right", va="top")
    for j, source in enumerate(("gas", "batteries")):
        part = table[table["source"] == source]
        total = part["capacity_mw"].sum() / 1000
        require(total, EXPECTED_CAPACITY[(letter, source)], 1, f"{source} at the end of {year}")
        x, y = TO_ALBERS.transform(part["longitude"].to_numpy(), part["latitude"].to_numpy())
        axis.scatter(x, y, s=part["capacity_mw"] * BUBBLE, color=COLORS[source], alpha=0.85 if j else 0.6, edgecolor=INK if j else "white", linewidth=0.4, marker=MARKERS[source], zorder=3 + j, clip_on=False)
        axis.text(0.98, 0.89 - 0.075 * j, f"{NAMES[source]}{chr(10) if j else ' '}{total:.1f} GW", transform=axis.transAxes, ha="right", va="top")
    frame_map(axis, outline)


def fleet_key(axis):
    axis.set_xlim(0, 84)
    axis.set_ylim(0, 11)
    axis.set_axis_off()
    axis.scatter([3], [7], s=30, color=COLORS["gas"])
    axis.scatter([15], [7], s=30, color=COLORS["batteries"], marker="s", edgecolor=INK, linewidth=0.4)
    axis.text(6, 7, "Gas", va="center")
    axis.text(18, 7, "Batteries", va="center")
    for x, size in ((42, 100), (56, 500), (74, 1500)):
        axis.scatter([x], [7], s=size * BUBBLE, facecolor="none", edgecolor=INK, linewidth=0.7)
        axis.text(x, 0.6, f"{size:,} MW", ha="center", fontsize=SMALL)


def heat_record(page, table):
    wide = table.pivot(index="day_of_summer", columns="summer", values="difference_from_normal_c")
    columns = np.append(wide.columns, wide.columns[-1] + 1) - 0.5
    norm = Normalize(-6, 6)
    axis = page.axes(16, 76, 100, 42)
    heat_map(axis, wide, ANOM, norm, columns)
    axis.invert_yaxis()
    axis.set_yticks([0, 30, 61, 92], ["1 June", "1 July", "1 Aug", "1 Sept"])
    axis.set_xticks([])
    page.bar((118.5, 76, 2.6, 42), ANOM, norm, [-6, -3, 0, 3, 6], ["−6", "−3", "0", "+3", "+6"], "Difference from normal (°C)", wide, "Fig. 1e, difference from normal (°C)")
    dry = table.groupby("summer")["dryness_mean_of_summer"].first()
    below = page.axes(16, 120.5, 100, 8)
    norm = Normalize(-2, 2)
    heat_map(below, dry.to_numpy()[None], WETDRY, norm, columns)
    for year in dry.index[dry <= WET_MARK]:
        below.plot([year - 0.28, year + 0.28], [0.5, 0.5], color=INK, linewidth=0.8)
    below.set_yticks([0.5], ["Dryness"])
    below.set_xticks(range(1960, 2030, 10))
    page.bar((118.5, 120.5, 2.6, 8), WETDRY, norm, [-1.6, 1.6], ["wet", "dry"], "", dry, "Fig. 1e, dryness (standardized)")
    for part, height in ((axis, SUMMER_DAYS), (below, 1)):
        part.add_patch(Rectangle((YEARS[0] - 0.5, 0), len(YEARS), height, fill=False, edgecolor=INK, linewidth=1.4, clip_on=False))


def hot_day_bars(axis, table):
    days = table.set_index("summer")["hot_days"]
    axis.bar(days.index, days, width=0.9, color=HOT(Normalize(-8, 22)(days.to_numpy())))
    axis.set_xlim(1950, 2027.5)
    axis.set_xticks([1960, 1990, 2020])
    axis.set_ylabel("Hot days per summer")
    for (first, last), expected, (x, y) in zip((figure_data.EARLY, figure_data.LATE), EXPECTED_HOT_DAYS, ((1968, 14.2), (1977, 18.4))):
        mean = days.loc[first:last].mean()
        require(mean, expected, 1, f"hot days {first}-{last}")
        axis.plot([first, last], [mean, mean], color="white", linewidth=3.4)
        axis.plot([first, last], [mean, mean], color=INK, linewidth=1.8)
        axis.text(x, y, f"{first}–{last}\nmean {mean:.1f}", ha="center")


def figure_1(frame, tables):
    page, outline = Page(136), state_outline()
    axes = [page.axes(2 + 44.3 * k, 6, 42, 48) for k in range(4)]
    warm, dry = Normalize(0.08, 0.22), Normalize(0, 0.12)
    draw_grid(axes[0], tables["a"], "warming_per_decade_standardized", HOT, warm, outline)
    draw_grid(axes[1], tables["b"], "drying_per_decade_standardized", DRY, dry, outline)
    every = {name: np.sort(pd.read_csv(config.P1_TREND_CSV, usecols=[short])[short].unique())[::6] for name, short in (("latitude", "lat"), ("longitude", "lon"))}
    weak = tables["b"].query("q_value >= 0.05")
    weak = weak[weak["latitude"].isin(every["latitude"]) & weak["longitude"].isin(every["longitude"])]
    axes[1].scatter(*TO_ALBERS.transform(weak["longitude"].to_numpy(), weak["latitude"].to_numpy()), s=1.6, color=INK, linewidth=0, zorder=5)
    page.bar((6, 56, 36, 2.6), HOT, warm, [0.08, 0.15, 0.22], ["0.08", "0.15", "0.22"], "Warming trend per decade\n(standardized units)", tables["a"]["warming_per_decade_standardized"], "Fig. 1a, warming trend per decade")
    page.bar((50, 56, 36, 2.6), DRY, dry, [0, 0.06, 0.12], ["0", "0.06", "0.12"], "Drying trend per decade\n(standardized units)", tables["b"]["drying_per_decade_standardized"], "Fig. 1b, drying trend per decade")
    regions = climate_regions()
    for axis, letter, year in zip(axes[2:], "cd", (config.P1_FLEET_YEARS[0], config.P1_FLEET_YEARS[-1])):
        fleet_map(axis, tables[letter], letter, year, outline, regions)
    fleet_key(page.axes(95, 54, 84, 11))
    heat_record(page, tables["e"])
    hot_day_bars(page.axes(143, 76, 35, 52.5), tables["f"])
    for left, letter in zip((1, 45.5, 90, 134.5), "abcd"):
        page.letter(left, 4.5, letter)
    page.letter(2, 75, "e")
    page.letter(133, 75, "f")
    return page


def figure_2(frame, tables):
    table, page = tables[""], Page(131)
    step = SUMMER_DAYS + SUMMER_GAP
    width = len(YEARS) * step - SUMMER_GAP
    starts = {year: i * step for i, year in enumerate(YEARS)}
    place = figure_data.day_of_summer(pd.DatetimeIndex(table["date"])) + table["date"].dt.year.map(starts).to_numpy()
    heat = np.full(width, np.nan)
    heat[place] = table["daily_maximum_c"]
    norm = Normalize(22, 38)
    axis = page.axes(14, 7, 146, 9)
    heat_map(axis, heat[None], WARMTH, norm)
    axis.set_axis_off()
    for year, start in starts.items():
        axis.text(start + SUMMER_DAYS / 2, 1.18, str(year), ha="center", weight="bold", fontsize=9)
    for day in np.flatnonzero(heat >= config.R1_HOT_C):
        axis.plot([day + 0.5] * 2, [-0.4, -0.1], color=INK, linewidth=0.9, clip_on=False)
    page.bar((163, 6, 2.6, 11), WARMTH, norm, [22, 30, 38], ["22", "30", "38"], "°C", heat, "Fig. 2a, daily maximum temperature (°C)")
    panels = (
        ("gas", HOT, Normalize(2, 24), [2, 13, 24], 22),
        ("imports", IMPM, Normalize(0, 11), [0, 5.5, 11], 59.5),
        ("batteries", BATM, Normalize(-10, 10), [-10, -5, 0, 5, 10], 97),
    )
    for letter, (source, cmap, norm, ticks, top) in zip("bcd", panels):
        grid = np.full((24, width), np.nan)
        grid[table["hour"], place] = table[f"{source}_mw"] / 1000
        axis = page.axes(14, top, 146, 32)
        heat_map(axis, grid, cmap, norm)
        empty = np.full_like(grid, np.nan)
        empty[table["hour"], place] = np.where(table[f"{source}_mw"].isna(), 1, np.nan)
        heat_map(axis, empty, ListedColormap([COLORS["steady"]]), Normalize(0, 1))
        axis.set_ylim(0, 24)
        axis.set_yticks([0, 6, 12, 17, 22])
        axis.set_xticks([])
        axis.set_ylabel("Hour of day")
        for start in starts.values():
            axis.add_patch(Rectangle((start, EVENING[0]), SUMMER_DAYS, EVENING[1] - EVENING[0], fill=False, edgecolor=INK, linewidth=0.8))
        label = f"{NAMES[source]} (GW)"
        page.bar((163, top + 1, 2.6, 30), cmap, norm, ticks, [number(v, 1 if v % 1 else 0) for v in ticks], label, grid, f"Fig. 2{letter}, {label}")
        page.letter(1, top + 2, letter)
    page.letter(1, 9.5, "a")
    return page


def draw_stack(axis, values):
    x = values.index.to_numpy() + 0.5
    for band in stack_bands(values):
        axis.fill_between(x, band["low"] / 1000, band["high"] / 1000, facecolor=COLORS[band["source"]], edgecolor="white", linewidth=0.6, zorder=2)
    axis.axhline(0, color=INK, linewidth=0.7, zorder=4)
    axis.plot(x, values["demand"] / 1000, color="white", linewidth=2.8, zorder=5)
    axis.plot(x, values["demand"] / 1000, color=INK, linewidth=1.6, zorder=6)


def source_labels(axis, year):
    axis.text(19.5, 31, "Gas", color="white", ha="center", va="center", zorder=9)
    axis.text(12.5, 12.5 if year < 2026 else 17.5, "Solar", ha="center", va="center", zorder=9)
    if year < 2026:
        axis.text(3.4, 12.6, "Imports", color="white", ha="center", va="center", zorder=9)
    else:
        axis.text(14.6, -7.2, "Batteries", va="center", zorder=9)


def draw_supply(tables, row_height, row_gap, large):
    top, count = 9, len(tables) // len(STATES)
    page = Page(top + count * row_height + (count - 1) * row_gap + 9)
    for i, table in enumerate(tables):
        row, column = divmod(i, len(STATES))
        year, state = int(table["summer"].iloc[0]), table["state"].iloc[0]
        values = table.set_index("hour")[[f"{name}_mw" for name in (*STACK, "demand")]].rename(columns=lambda name: name[:-3])
        axis = page.axes((11, 69, 130)[column], top + row * (row_height + row_gap), 49, row_height)
        axis.axvspan(*EVENING, color=SHADE, linewidth=0, zorder=0)
        draw_stack(axis, values)
        axis.set_xlim(0.5, 23.5)
        axis.set_xticks([6, 12, 18], ["06:00", "12:00", "18:00"] if row == count - 1 else [])
        if state == "added":
            axis.set_ylim(-3.8, 12.3 if large else 12.8)
            axis.set_yticks([0, 5, 10])
        else:
            axis.set_ylim(-10.5, 56 if large else 58)
            axis.set_yticks([0, 20, 40])
        if column != 1:
            axis.set_ylabel(("Change (GW)" if column else "Supply (GW)") if large else "GW")
        text = STATE_LABELS[state].format(year=year, days=table["days"].iloc[0])
        axis.text(0.115 if large else 0.03, 0.965, text, transform=axis.transAxes, va="top", fontsize=TEXT if large else SMALL, zorder=9)
        if large:
            axis.text(0.02, 0.985, "abcdefghi"[i], transform=axis.transAxes, weight="bold", fontsize=LETTER, va="top")
            if state == "hot":
                source_labels(axis, year)
    handles = [Patch(facecolor=COLORS[name], edgecolor=AXIS, linewidth=0.4, label=NAMES[name]) for name in reversed(STACK)]
    handles.append(Line2D([], [], color=INK, linewidth=1.6, label="Demand"))
    page.figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.3 / page.height), ncols=8, frameon=False, handlelength=1.1, handletextpad=0.4, columnspacing=1.0)
    return page


def figure_3(frame, tables):
    return draw_supply(list(tables.values()), 42, 3.5, True)


def figure_si1(frame, tables):
    return draw_supply(figure_data.supply(YEARS), 20.8, 2.4, False)


def year_bar(axis):
    for i, color in enumerate(summer_colors().values()):
        axis.add_patch(Rectangle((0, i), 1, 1, color=color, linewidth=0))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, len(YEARS))
    axis.set_xticks([])
    axis.yaxis.tick_right()
    axis.set_yticks(np.arange(len(YEARS)) + 0.5, YEARS)
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)


def figure_4(frame, tables):
    page, colors = Page(74), summer_colors()
    for i, (letter, source) in enumerate(zip("abc", ("need", "gas", "batteries"))):
        table, column = tables[letter], f"{source}_mw"
        axis = page.axes(11 + 54.5 * i, 6, 42, 57)
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        points = table[table["kind"] == "evening"]
        points = points.iloc[np.random.default_rng(config.SEED_RESAMPLING).permutation(len(points))]
        axis.scatter(points["daily_maximum_c"], points[column] / 1000, s=9, c=[colors[year] for year in points["summer"]], alpha=0.45, linewidth=0, zorder=2)
        axis.axvline(config.R1_HOT_C, color=INK, linewidth=0.8, linestyle=DASHES, zorder=3)
        for year in YEARS:
            part = table[(table["kind"] == "fitted line") & (table["summer"] == year)]
            axis.plot(part["daily_maximum_c"], part[column] / 1000, color="white", linewidth=3, zorder=4)
            axis.plot(part["daily_maximum_c"], part[column] / 1000, color=colors[year], linewidth=1.9, zorder=5)
        axis.set_xlim(19.5, 42.5)
        axis.set_ylim(-1, 36)
        axis.set_yticks(range(0, 36, 5))
        axis.set_xticks([20, 25, 30, 35, 40])
        axis.set_ylabel(f"{source.capitalize()} (GW)")
        axis.set_xlabel("Daily maximum (°C)")
        axis.text(config.R1_HOT_C + 0.4, 35.2 if i else -0.2, "hot days", color=MUTED, va="top" if i else "bottom", fontsize=SMALL)
        page.letter(2 + 54.5 * i, 4.5, letter)
    year_bar(page.axes(166, 6, 3.4, 57))
    return page


def figure_5(frame, tables):
    page, norm = Page(120), Normalize(-2, 8)
    drawn = []
    for i, source in enumerate(figure_data.SOURCE_OUTCOME):
        left = 13 + 51.5 * i
        grid = tables["abc"[i]].pivot(index="summer", columns="hour", values=f"{source}_change_mw").loc[list(YEARS)] / 1000
        drawn.append(grid.to_numpy())
        axis = page.axes(left, 7, 47, 52)
        heat_map(axis, grid, CHG, norm, lines=0.6)
        for row, column in zip(*np.nonzero(grid.to_numpy() <= -0.5)):
            axis.plot([column + 0.28, column + 0.72], [row + 0.5] * 2, color=INK, linewidth=0.7)
        axis.add_patch(Rectangle((EVENING[0], 0), EVENING[1] - EVENING[0], len(YEARS), fill=False, edgecolor=INK, linewidth=1.6, zorder=5, clip_on=False))
        axis.set_ylim(len(YEARS), 0)
        axis.set_xticks([0, 6, 12, 18, 24])
        axis.tick_params(axis="x", length=2.5)
        axis.set_yticks(np.arange(len(YEARS)) + 0.5, YEARS if i == 0 else [])
        axis.set_xlabel(f"Hour of day, {source}")
        evening_panel(page.axes(left, 75, 47, 34), tables["def"[i]], "def"[i], source)
        shift = 3.6 if i else 11
        page.letter(left - shift, 4.5, "abc"[i])
        page.letter(left - shift, 73.5, "def"[i])
    page.bar((166.5, 7, 2.8, 52), CHG, norm, [-2, 0, 2, 4, 6, 8], ["−2", "0", "+2", "+4", "+6", "+8"], "Change on a hot day (GW)", np.stack(drawn), "Fig. 5a–c, change on a hot day (GW)")
    return page


def evening_panel(axis, table, letter, source):
    rows = table.set_index("summer") / 1000
    mean = rows.loc["mean of nine summers"]
    digits = 1 if abs(mean["change_mw"]) >= 0.05 else 2
    require(mean["change_mw"], EXPECTED_EVENING[letter], digits, f"mean evening effect of {source}")
    rows = rows.drop(index="mean of nine summers")
    years = rows.index.astype(int)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.axhspan(mean["low_mw"], mean["high_mw"], color=COLORS[source], alpha=0.25, linewidth=0)
    axis.axhline(mean["change_mw"], color=COLORS[source], linewidth=1.4)
    axis.axhline(0, color=INK, linewidth=0.8)
    axis.vlines(years, rows["low_mw"], rows["high_mw"], color=INK, linewidth=1.1, zorder=3)
    axis.scatter(years, rows["change_mw"], s=26, color=COLORS[source], edgecolor=INK, linewidth=0.7, zorder=4, marker=MARKERS[source])
    axis.set_ylim(-3, 8.6)
    axis.set_yticks([-2, 0, 2, 4, 6, 8], ["−2", "0", "2", "4", "6", "8"] if source == "gas" else [])
    axis.set_xticks([2018, 2020, 2022, 2024, 2026])
    axis.set_xlim(2017.3, 2026.7)
    axis.set_xlabel("Summer")
    if source == "gas":
        axis.set_ylabel("Evening change (GW)")
    axis.text(0.5, 0.52 if source == "gas" else 0.94, f"{NAMES[source]}: mean {signed(mean['change_mw'], digits)} GW", transform=axis.transAxes, ha="center", va="top")


def need_plane(page, table):
    axis, norm = page.axes(13, 84, 74, 51), Normalize(8, 32)
    points = table[table["kind"] == "evening"].sort_values("need_mw")
    need = points["need_mw"] / 1000
    axis.scatter(points["daily_maximum_c"], points["dryness_standardized"], c=need, cmap=YEAR, norm=norm, s=13, edgecolor="white", linewidth=0.3, zorder=3)
    surface = table[table["kind"] == "fitted surface"].pivot(index="dryness_standardized", columns="daily_maximum_c", values="need_mw") / 1000
    levels = [15, 20, 25, 30]
    lines = axis.contour(surface.columns, surface.index, surface.to_numpy(), levels=levels, colors=INK, linewidths=0.9, linestyles="dashed", zorder=4)
    row = surface.iloc[np.abs(surface.index.to_numpy() - 1.6).argmin()]
    axis.clabel(lines, fmt="%d", fontsize=TEXT, manual=[(np.interp(level, row, row.index), row.name) for level in levels])
    axis.set_xlim(20, 42.3)
    axis.set_ylim(-1.6, 2.4)
    axis.set_yticks([-1, 0, 1, 2], ["−1", "0", "1", "2"])
    axis.set_xlabel("Daily maximum temperature (°C)")
    axis.set_ylabel("Dryness (standardized)")
    page.bar((89, 88, 2.8, 43), YEAR, norm, [8, 16, 24, 32], ["8", "16", "24", "32"], "Evening need (GW)", need, "Fig. 6c, evening need (GW)")


def model_rows(axis, table):
    limit = config.SESOI_MW / 1000
    axis.axvspan(-limit, limit, color=SHADE, linewidth=0)
    axis.axvline(0, color=INK, linewidth=0.8)
    for side in (-limit, limit):
        axis.axvline(side, color=INK, linewidth=0.8, linestyle=DASHES)
    for i, row in table.iterrows():
        long = row["model"].startswith("2010")
        color = COLORS["gas"] if long else COLORS["imports"]
        axis.hlines(i, row["low_mw"] / 1000, row["high_mw"] / 1000, color=color, linewidth=1.8, zorder=3)
        axis.scatter(row["extra_need_mw"] / 1000, i, s=34, color=color, edgecolor="white", linewidth=0.6, marker="D" if long else "o", zorder=4)
    axis.set_yticks(range(len(table)), table["model"])
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)
    axis.set_ylim(len(table) - 0.5, -0.5)
    axis.set_xlim(-0.85, 0.85)
    axis.set_xticks([-0.6, 0, 0.6], ["−0.6", "0", "+0.6"])
    axis.set_xlabel("Extra need when hot\nand dry (GW)")


def figure_6(frame, tables):
    page, outline = Page(149), state_outline()
    warm, rain = Normalize(0, 16), Normalize(10, 70)
    draw_grid(page.axes(8, 3, 62, 72), tables["a"], "difference_from_normal_c", HOT, warm, outline)
    page.bar((73, 16, 2.8, 44), HOT, warm, [0, 4, 8, 12, 16], ["0", "+4", "+8", "+12", "+16"], "Difference from normal (°C)", tables["a"]["difference_from_normal_c"], "Fig. 6a, difference from normal (°C)")
    draw_grid(page.axes(97, 3, 62, 72), tables["b"], "percent_of_normal", DRY.reversed(), rain, outline)
    page.bar((162, 16, 2.8, 44), DRY.reversed(), rain, [10, 30, 50, 70], ["10", "30", "50", "70"], "Precipitation (% of normal)", tables["b"]["percent_of_normal"], "Fig. 6b, precipitation (% of normal)")
    need_plane(page, tables["c"])
    model_rows(page.axes(141, 84, 37, 51), tables["d"])
    for letter, left, top in (("a", 2, 6.5), ("b", 91, 6.5), ("c", 2, 83), ("d", 113, 83)):
        page.letter(left, top, letter)
    return page


def figure_si2(frame, tables):
    days, table = figure_data.coverage(frame)
    grid = days.pivot(index="summer", columns="day_of_summer", values="closure_mw") / 1000
    for year, expected in zip(YEARS, EXPECTED_CLOSURE):
        require(grid.loc[year].median(), expected, 3, f"the median closure of {year}")
    page, norm = Page(83), Normalize(-2, 2)
    axis = page.axes(12, 6, 104, 64)
    axis.set_facecolor(INK)
    heat_map(axis, grid, CLOSURE, norm)
    for row in range(1, len(YEARS)):
        axis.axhline(row, color="white", linewidth=2)
    axis.set_ylim(len(YEARS), 0)
    axis.set_yticks(np.arange(len(YEARS)) + 0.5, YEARS)
    axis.set_xticks([0, 30, 61, 92], ["1 June", "1 July", "1 Aug", "1 Sept"])
    page.bar((118.5, 6, 2.8, 64), CLOSURE, norm, [-2, -1, 0, 1, 2], ["−2", "−1", "0", "+1", "+2"], "Closure (GW)", grid, "Supplementary Fig. 2a, closure (GW)")
    side, table = page.axes(139, 6, 38, 64), table.set_index("year")
    size = table["median_abs_closure_mw"] / 1000
    side.barh(np.arange(len(YEARS)) + 0.5, size, height=0.6, color=COLORS["imports"])
    for row, year in enumerate(YEARS):
        side.text(size[year] + 0.04, row + 0.5, table.loc[year, "valid_evenings"], va="center")
    side.set_ylim(len(YEARS), 0)
    side.set_yticks([])
    side.set_xlim(0, 1.45)
    side.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    side.set_xlabel("Median absolute closure\n(GW)")
    page.letter(2, 4.5, "a")
    page.letter(134, 4.5, "b")
    return page


FIGURES = dict(zip(config.F1_MAIN_NAMES, (figure_1, figure_2, figure_3, figure_4, figure_5, figure_6, figure_si1, figure_si2)))


def captions():
    parts = config.F1_CAPTIONS_SOURCE.read_text(encoding="utf-8").split("## ")[1:]
    texts = {name.strip(): text.strip() for name, text in (part.split("\n", 1) for part in parts)}
    if tuple(texts) != config.F1_FIGURE_NAMES:
        raise ValueError("the captions and the figures differ")
    return texts


def write_captions():
    atomic.write_text("".join(f"## {name}\n\n{text}\n\n" for name, text in captions().items()), config.F1_CAPTIONS_PATH)


def draw(name, frame):
    source = figure_data.MAIN.get(name.split("_")[0])
    return FIGURES[name](frame, source(frame) if source else {})


def write_source_data(frame):
    rows = []
    notes = {**figure_data.NOTES, **supplement_source.NOTES}
    for name, build in {**figure_data.MAIN, **supplement_source.SUPPLEMENT}.items():
        for letter, table in build(frame).items():
            label = f"{name}_{letter}" if letter else name
            atomic.write_csv(table, config.F1_SOURCE_DIR / f"{label}.csv", index=False, float_format="%.6f")
            rows.append(f"- `{label}.csv`: {notes[label]}.\n")
    head = "# Source data of the figures\n\nOne file per panel. Units are in the column names; hours are local and mark the start of the hour. An empty cell is a missing value.\n\n"
    atomic.write_text(head + "".join(rows), config.F1_SOURCE_DIR / "README.md")


def finish(page, name, log_path):
    paths = config.F1_FIGURE_PATHS[name]
    save(page, paths)
    check_grey_colourblind.check(paths["png"])
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    log[name] = {"font": pick_font(), "sha256": {path.name: run_main_results.sha256_of(path) for path in paths.values()}, "scales": page.scales, **({"largest_difference": page.largest} if hasattr(page, "largest") else {})}
    atomic.write_text(json.dumps(log, indent=1) + "\n", log_path)
    for row in page.scales:
        print(f"  {row['bar']}: p2 {row['p2']:.3g}, p98 {row['p98']:.3g}, range {row['from']:g} to {row['to']:g}, arrows {row['arrows']}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=tuple(FIGURES), default=list(FIGURES))
    parser.add_argument("--source-data", action="store_true")
    options = parser.parse_args(argv)
    config.ensure_dirs()
    frame, _, _ = run_summer_2026.combined_frame()
    if options.source_data:
        write_source_data(frame)
    for name in options.only:
        started = time.monotonic()
        with styled():
            finish(draw(name, frame), name, config.F1_MAIN_LOG)
        print(f"[{time.monotonic() - started:5.1f} s] {name}", flush=True)
    write_captions()


if __name__ == "__main__":
    main()
