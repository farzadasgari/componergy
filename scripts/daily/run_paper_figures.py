import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from pyproj import Transformer

from componergy.daily import config
from componergy.daily.data import atomic
from componergy.daily.models import paper_numbers
from scripts.daily import run_main_results, run_summer_2026

MM = 1 / 25.4
WIDTH = 180 * MM
FONTS = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
INK, MUTED, AXIS, GRID = "#1a1a1a", "#666666", "#8a8a8a", "#e8e8e8"
SHADE, LAND = "#ececef", "#efede8"
COLORS = {"steady": "#C9C5BD", "hydro": "#7FB2DC", "wind": "#A9C9A4", "solar": "#E3B023", "imports": "#3B6FB6", "batteries": "#0B9E77", "gas": "#D9480F", "demand": "#111111"}
NAMES = {"gas": "Gas", "batteries": "Batteries", "imports": "Imports", "solar": "Solar", "wind": "Wind", "hydro": "Hydro", "steady": "Nuclear and other steady"}
STACK = ("steady", "hydro", "wind", "solar", "imports", "batteries", "gas")
MEMBERS = {"steady": paper_numbers.STEADY, "hydro": ("large_hydro", "small_hydro")}
SUMMER_RAMP = mcolors.LinearSegmentedColormap.from_list("summers", ["#2B1A54", "#7A2E7E", "#D1495B", "#F28E2B", "#F6C445"])
CHANGE = mcolors.LinearSegmentedColormap.from_list("change", ["#123a73", "#5f97d3", "#f5f3ef", "#ee8a4f", "#9c2703"])
NEED = mcolors.LinearSegmentedColormap.from_list("need", ["#f8ecc9", "#F6C445", "#ee7d33", "#b8283b", "#2B1A54"])
EVENTS = ("Heatwave", "Drought", "Compound")
EVENING_SPAN = (config.EVENING_START_HOUR, config.EVENING_END_HOUR + 1)
ALBERS = "EPSG:3310"
TO_ALBERS = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True)
BUBBLE = 0.34
OFFSHORE = ("North Coast", "Central Coast", "South Coast")
LABEL_SPOTS = {"North Coast": (-124.85, 39.35), "Central Coast": (-122.75, 35.75), "South Coast": (-117.95, 32.35), "Northeast": (-120.62, 41.1), "Southern Interior": (-117.06, 33.74)}
SOURCE_OUTCOME = {"gas": "O2", "imports": "O4", "batteries": "O6"}


def pick_font():
    for path in font_manager.findSystemFonts():
        if "arial" in path.lower() or "helvetica" in path.lower():
            font_manager.fontManager.addfont(path)
    known = {entry.name for entry in font_manager.fontManager.ttflist}
    return next(name for name in FONTS if name in known)


def style():
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [pick_font()],
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
    }


def read(name):
    return pd.read_csv(config.P1_TABLE_PATHS[name])


def summer_colors():
    return {year: SUMMER_RAMP(i / (len(config.V26_YEARS) - 1)) for i, year in enumerate(config.V26_YEARS)}


def place(figure, left, top, width, height):
    size = figure.get_size_inches() / MM
    return figure.add_axes([left / size[0], 1 - (top + height) / size[1], width / size[0], height / size[1]])


def canvas(height):
    return plt.figure(figsize=(WIDTH, height * MM))


def heading(axis, letter, text="", gap=3.0, shift=0.0):
    box = axis.get_window_extent()
    size = axis.figure.get_size_inches() * axis.figure.dpi
    unit = axis.figure.dpi * MM
    x, y = (box.x0 + shift * unit) / size[0], (box.y1 + gap * unit) / size[1]
    axis.figure.text(x, y, letter, fontsize=9.5, fontweight="bold", va="baseline")
    if text:
        axis.figure.text(x + 4.2 * unit / size[0], y, text, fontsize=9.5, fontweight="bold", va="baseline")


def group_sources(part, column):
    wide = part.pivot(index="hour", columns="source", values=column)
    out = pd.DataFrame({name: wide[list(MEMBERS.get(name, (name,)))].sum(axis=1) for name in STACK})
    return out.assign(demand=wide["demand"])


def stack_bands(values):
    bands = []
    for sign, order in ((1, STACK), (-1, STACK)):
        edge = np.zeros(len(values))
        for name in order:
            part = np.clip(sign * values[name].to_numpy(), 0, None)
            if part.max() <= 0:
                continue
            outer = edge + part
            low, high = (edge, outer) if sign > 0 else (-outer, -edge)
            bands.append({"source": name, "low": low, "high": high})
            edge = outer
    return bands


def draw_stack(axis, values):
    x = values.index.to_numpy() + 0.5
    for band in stack_bands(values):
        axis.fill_between(x, band["low"] / 1000, band["high"] / 1000, facecolor=COLORS[band["source"]], edgecolor="white", linewidth=0.45, zorder=2)
    axis.axhline(0, color=INK, linewidth=0.6, zorder=4)
    axis.plot(x, values["demand"] / 1000, color="white", linewidth=2.1, zorder=5, alpha=0.6)
    axis.plot(x, values["demand"] / 1000, color=COLORS["demand"], linewidth=1.3, zorder=6)


def area_label(axis, values, name, hour, text=None, color="white"):
    band = next(b for b in stack_bands(values) if b["source"] == name and b["high"].max() > 0)
    i = int(hour)
    axis.text(hour + 0.5, (band["low"][i] + band["high"][i]) / 2000, text or NAMES[name], color=color, fontsize=7, ha="center", va="center", zorder=8)


def draw_supply(years, row_height, row_gap, top, labels):
    means, hours, levels = read("f1_day_means"), read("n8_hours"), read("n1_levels").set_index(["outcome", "year"])["contrast_mw"]
    height = top + len(years) * row_height + (len(years) - 1) * row_gap + 9
    figure = canvas(height)
    lefts, width = (11, 68, 129), 50
    letters = iter("abcdefghi")
    for r, year in enumerate(years):
        y = top + r * (row_height + row_gap)
        for c, state in enumerate(("typical", "hot", "added")):
            axis = place(figure, lefts[c], y, width, row_height)
            axis.axvspan(*EVENING_SPAN, color=SHADE, linewidth=0, zorder=0)
            if state == "added":
                values = group_sources(hours[hours["year"] == year], "contrast_mw")
                axis.set_ylim(-3.6, 11)
                axis.set_yticks([0, 5, 10])
            else:
                part = means[(means["year"] == year) & (means["state"] == state)]
                values = group_sources(part, "mean_mw")
                axis.set_ylim(-10.5, 50)
                axis.set_yticks([0, 20, 40])
            draw_stack(axis, values)
            axis.set_xlim(0.5, 23.5)
            axis.set_xticks([6, 12, 18], ["06:00", "12:00", "18:00"] if r == len(years) - 1 else [])
            if c != 1:
                axis.set_ylabel("GW", labelpad=1.5 if c == 0 else 2)
            indent = 0.105 if labels else 0.03
            if labels:
                axis.text(0.025, 0.965, next(letters), transform=axis.transAxes, fontsize=9, fontweight="bold", va="top")
            if state == "added":
                gas, battery = (signed(levels[(name, year)] / 1000) for name in ("O2", "O6"))
                axis.text(indent, 0.955, f"evening: gas {gas} GW,\nbatteries {battery} GW", transform=axis.transAxes, color=MUTED, fontsize=7, va="top", linespacing=1.15)
            else:
                axis.text(indent, 0.955, f"{int(part['days'].iloc[0])} days", transform=axis.transAxes, color=MUTED, fontsize=7, va="top")
            if c == 0:
                axis.text(0.975, 0.965, str(year), transform=axis.transAxes, fontsize=12, fontweight="bold", va="top", ha="right")
            if r == 0:
                title = {"typical": "Typical summer day", "hot": "Hot day", "added": "What the heat adds"}[state]
                figure.text(lefts[c] / 180, 1 - (top - 2.2) / height, title if labels else f"{next(letters)}   {title}", fontsize=9.5, fontweight="bold")
            if labels and state == "hot":
                area_label(axis, values, "gas", 19)
                if year == 2026:
                    area_label(axis, values, "solar", 12, color=INK)
                    area_label(axis, values, "batteries", 20.4)
                    axis.text(10.6, -3.6, "charging", color="white", fontsize=7, ha="center", va="center", zorder=8)
                else:
                    area_label(axis, values, "imports", 3)
                    area_label(axis, values, "solar", 12, color=INK)
    handles = [Patch(facecolor=COLORS[name], label=NAMES[name]) for name in ("gas", "batteries", "imports", "solar", "wind", "hydro", "steady")]
    handles.append(Line2D([], [], color=COLORS["demand"], linewidth=1.3, label="Demand"))
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.6 / height), ncols=8, frameon=False, handlelength=1.2, handleheight=0.9, handletextpad=0.45, columnspacing=1.35)
    return figure


def figure_1():
    return draw_supply(config.P1_DAY_YEARS, 42, 4.5, 13, True)


def figure_si1():
    return draw_supply(config.V26_YEARS, 21.5, 2.6, 13, False)


def signed(value, digits=1):
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text.replace("-", "−")


def figure_2(frame):
    lines, colors = read("f2_lines"), summer_colors()
    figure = canvas(76)
    panels = (("O5", "Need from flexible supply"), ("O2", "Met by gas"), ("O6", "Met by batteries"))
    order = np.random.default_rng(config.SEED_RESAMPLING).permutation(len(frame))
    shuffled = frame.iloc[order]
    levels = read("n1_levels")
    for i, (name, title) in enumerate(panels):
        axis = place(figure, 11 + i * 52, 9, 47, 56)
        axis.grid(axis="y", color=GRID, linewidth=0.5)
        axis.scatter(shuffled["H1"], shuffled[name] / 1000, s=6.5, c=[colors[y] for y in shuffled.index.year], alpha=0.42, linewidth=0, zorder=2, rasterized=False)
        axis.axvline(config.R1_HOT_C, color=INK, linewidth=0.6, linestyle=(0, (3, 2.2)), zorder=3)
        for year in config.V26_YEARS:
            part = lines[(lines["outcome"] == name) & (lines["year"] == year)]
            axis.plot(part["h1_c"], part["fitted_mw"] / 1000, color="white", linewidth=2.5, zorder=4, solid_capstyle="round")
            axis.plot(part["h1_c"], part["fitted_mw"] / 1000, color=colors[year], linewidth=1.5, zorder=5, solid_capstyle="round")
        axis.set_xlim(19.5, 42.6)
        axis.set_ylim(-1.2, 37)
        axis.set_xticks([20, 25, 30, 35, 40])
        axis.set_yticks(range(0, 36, 5))
        axis.set_xlabel("Daily maximum temperature (°C)")
        if i:
            axis.set_yticklabels([])
        else:
            axis.set_ylabel("Evening mean (GW)")
        axis.text(config.R1_HOT_C + 0.35, 36.3, "hot day", color=MUTED, fontsize=7, va="center")
        heading(axis, "abc"[i], title)
    bar = place(figure, 167, 9, 3.2, 56)
    years = config.V26_YEARS
    for i, year in enumerate(years):
        bar.add_patch(Rectangle((0, i), 1, 1, color=colors[year], linewidth=0))
    bar.set_xlim(0, 1)
    bar.set_ylim(0, len(years))
    bar.set_xticks([])
    bar.yaxis.tick_right()
    bar.set_yticks(np.arange(len(years)) + 0.5, years)
    bar.tick_params(length=0, pad=2)
    bar.spines[:].set_visible(False)
    return figure


def figure_3():
    hours, levels = read("n8_hours"), read("n1_levels")
    means = pd.read_csv(run_summer_2026.table_path("w1_t1_mean")).set_index("outcome")
    figure = canvas(114)
    norm = mcolors.Normalize(-8.5, 8.5)
    years = list(config.V26_YEARS)
    for i, (source, name) in enumerate(SOURCE_OUTCOME.items()):
        left = 12 + i * 52.5
        axis = place(figure, left, 8, 48, 50)
        grid = hours[hours["source"] == source].pivot(index="year", columns="hour", values="contrast_mw").loc[years] / 1000
        axis.pcolormesh(np.arange(25), np.arange(len(years) + 1), grid.to_numpy(), cmap=CHANGE, norm=norm, edgecolor="white", linewidth=0.5)
        axis.add_patch(Rectangle((EVENING_SPAN[0], 0), EVENING_SPAN[1] - EVENING_SPAN[0], len(years), fill=False, edgecolor=INK, linewidth=1.3, zorder=5, clip_on=False))
        axis.set_ylim(len(years), 0)
        axis.set_xlim(0, 24)
        axis.set_xticks([0, 6, 12, 18, 24])
        axis.set_yticks(np.arange(len(years)) + 0.5, years if i == 0 else [])
        axis.tick_params(axis="y", length=0)
        axis.spines[:].set_visible(False)
        axis.set_xlabel("Hour of day")
        heading(axis, "abc"[i], NAMES[source])
        lower = place(figure, left, 76, 48, 30)
        rows = levels[levels["outcome"] == name].set_index("year").drop(columns="outcome").loc[years] / 1000
        spread = means.loc[name] / 1000
        lower.grid(axis="y", color=GRID, linewidth=0.5)
        lower.axhspan(spread["low"], spread["high"], color=COLORS[source], alpha=0.16, linewidth=0, zorder=1)
        lower.axhline(spread["mean"], color=COLORS[source], linewidth=0.9, zorder=2)
        lower.axhline(0, color=INK, linewidth=0.6, zorder=2)
        lower.vlines(years, rows["contrast_mw_low"], rows["contrast_mw_high"], color=COLORS[source], linewidth=1.1, zorder=3)
        lower.scatter(years, rows["contrast_mw"], s=10, color=COLORS[source], linewidth=0, zorder=4)
        lower.set_ylim(-3, 9)
        lower.set_yticks([-2, 0, 2, 4, 6, 8], ["−2", "0", "2", "4", "6", "8"] if i == 0 else [])
        lower.set_xlim(2017.4, 2026.6)
        lower.set_xticks([2018, 2020, 2022, 2024, 2026])
        lower.set_xlabel("Summer")
        if i == 0:
            lower.set_ylabel("Evening change (GW)")
        text = f"mean {signed(spread['mean'])} ({signed(spread['low'])} to {signed(spread['high'])})"
        lower.text(2017.7, 3, text, color=MUTED, fontsize=7, va="center")
        heading(lower, "def"[i], f"{NAMES[source]}, evening")
    bar = place(figure, 168, 8, 3, 50)
    show_scale(figure, bar, CHANGE, norm, [-8, -4, 0, 4, 8], ["−8", "−4", "0", "+4", "+8"], "Change on a hot day (GW)")
    return figure


def show_scale(figure, axis, cmap, norm, ticks, labels, title, orientation="vertical", extend="neither"):
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=axis, orientation=orientation, extend=extend)
    bar.set_ticks(ticks, labels=labels)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, width=0.5, pad=1.5)
    bar.set_label(title, labelpad=2)
    bar.solids.set_edgecolor("face")
    return bar


def state_outline():
    states = gpd.read_file(config.P1_STATE_PATH)
    return states[states["STUSPS"] == "CA"].to_crs(ALBERS)


def climate_regions():
    return gpd.read_file(config.P1_REGIONS_PATH).set_index("Region").to_crs(ALBERS)


def trend_grid(name, sign):
    table = pd.read_csv(config.P1_TREND_CSV)
    land = table[f"{name}_q_value"].notna()
    table["value"] = (sign * table[f"{name}_slope_per_decade"]).where(land)
    value = table.pivot(index="lat", columns="lon", values="value")
    q = table.pivot(index="lat", columns="lon", values=f"{name}_q_value")
    return {"value": value.to_numpy(), "q": q.to_numpy(), "lat": value.index.to_numpy(), "lon": value.columns.to_numpy()}


def edges(centres):
    half = np.diff(centres) / 2
    return np.concatenate([[centres[0] - half[0]], centres[:-1] + half, [centres[-1] + half[-1]]])


def draw_grid(axis, lat, lon, value, cmap, norm):
    x, y = TO_ALBERS.transform(*np.meshgrid(edges(lon), edges(lat)))
    axis.pcolormesh(x, y, value, cmap=cmap, norm=norm, rasterized=True, zorder=2)


def frame_map(axis, outline):
    outline.boundary.plot(ax=axis, color=INK, linewidth=0.7, zorder=6)
    x0, y0, x1, y1 = outline.total_bounds
    axis.set_xlim(x0 - 12000, x1 + 12000)
    axis.set_ylim(y0 - 22000, y1 + 12000)
    axis.set_aspect("equal", adjustable="box", anchor="W")
    axis.set_axis_off()


def grid_table(table, column):
    wide = table.pivot(index="lat", columns="lon", values=column)
    return wide.index.to_numpy(), wide.columns.to_numpy(), wide.to_numpy()


def dry_bands(frame, gap=0.12):
    means = frame.groupby(frame.index.year)["D1"].mean().sort_values()
    groups = [[means.index[0]]]
    for previous, year in zip(means.index[:-1], means.index[1:]):
        if means[year] - means[previous] < gap:
            groups[-1].append(year)
        else:
            groups.append([year])
    return [(float(means[group].mean()), str(group[0]) if len(group) == 1 else f"{min(group)}–{max(group)}") for group in groups]


def interaction_rows():
    main = pd.read_csv(run_summer_2026.table_path("w1_t4_interaction")).set_index(["outcome", "era"])
    long = read("n4_long_record").set_index(["outcome", "era"])
    first = next(name for name in long.index.get_level_values(0) if name.endswith("O5 2018-2026"))
    return [
        ("CAISO wind", main.loc[("O5", "linear")]),
        ("EIA wind", main.loc[("O5_windEIA", "linear")]),
        ("Sum of supply", main.loc[("O5_supply", "linear")]),
        ("Step in 2021", main.loc[("O5", "step")]),
        ("2010–2026", long.loc[(first, "linear")]),
        ("2010–2026, step", long.loc[(first, "step")]),
    ]


def figure_4(frame):
    grids, outline = read("f4_grids"), state_outline()
    info = json.loads(config.P1_LOG.read_text(encoding="utf-8"))["grids"]
    figure = canvas(150)
    maps = (
        ("tmax_anomaly_c", mcolors.Normalize(-16, 16), CHANGE, [-16, -8, 0, 8, 16], ["−16", "−8", "0", "+8", "+16"], "Difference from normal (°C)", f"Hottest day, {pd.Timestamp(info['hottest_day']):%-d %B %Y}", "both"),
        ("prcp_percent", mcolors.Normalize(0, 200), CHANGE.reversed(), [0, 50, 100, 150, 200], ["0", "50", "100", "150", "200"], "Percent of normal", f"Rain in the year before summer {info['driest_summer']}", "neither"),
    )
    for i, (column, norm, cmap, ticks, labels, title, name, extend) in enumerate(maps):
        left = 6 + i * 90
        axis = place(figure, left, 9, 66, 70)
        lat, lon, value = grid_table(grids, column)
        draw_grid(axis, lat, lon, value, cmap, norm)
        frame_map(axis, outline)
        figure.text(left / 180, 1 - 5.6 / 150, f"{'ab'[i]}   {name}", fontsize=9.5, fontweight="bold")
        bar = place(figure, left + 65, 26, 3, 38)
        show_scale(figure, bar, cmap, norm, ticks, labels, title, extend=extend)
    axis = place(figure, 12, 89, 88, 50)
    surface = read("f4_need_surface").pivot(index="d1", columns="h1_c", values="need_mw") / 1000
    rows = frame[frame["O5"].notna()].sort_values("O5")
    norm = mcolors.Normalize(5, 35)
    axis.scatter(rows["H1"], rows["D1"], c=rows["O5"] / 1000, cmap=NEED, norm=norm, s=9, edgecolor="white", linewidth=0.25, zorder=3)
    lines = axis.contour(surface.columns, surface.index, surface.to_numpy(), levels=[15, 20, 25, 30], colors=INK, linewidths=0.8, linestyles=[(0, (4, 2))], zorder=4)
    spots = []
    for level in (15, 20, 25, 30):
        row = surface.iloc[np.abs(surface.index.to_numpy() - 1.62).argmin()]
        spots.append((float(np.interp(level, row, row.index)), float(row.name)))
    axis.clabel(lines, fmt="%d GW", fontsize=7, manual=spots, inline_spacing=2)
    for value, text in dry_bands(frame):
        axis.text(42.6, value, text, color=MUTED, fontsize=7, va="center")
    axis.set_xlim(20, 42.3)
    axis.set_ylim(-1.55, 2.35)
    axis.set_xticks([20, 25, 30, 35, 40])
    axis.set_yticks([-1, 0, 1, 2], ["−1", "0", "1", "2"])
    axis.set_xlabel("Daily maximum temperature (°C)")
    axis.set_ylabel("Dryness (standardized)")
    heading(axis, "c", "Need in every evening")
    inset = place(figure, 70, 80.5, 30, 1.8)
    show_scale(figure, inset, NEED, norm, [5, 15, 25, 35], ["5", "15", "25", "35 GW"], "", orientation="horizontal")
    axis = place(figure, 143, 89, 33, 50)
    found = interaction_rows()
    limit = config.SESOI_MW / 1000
    axis.axvspan(-limit, limit, color=SHADE, linewidth=0, zorder=0)
    for side in (-limit, limit):
        axis.axvline(side, color=INK, linewidth=0.6, linestyle=(0, (3, 2.2)), zorder=1)
    axis.axvline(0, color=AXIS, linewidth=0.6, zorder=1)
    for i, (label, row) in enumerate(found):
        color = "#7A2E7E" if label.startswith("2010") else INK
        axis.hlines(i, row["low"] / 1000, row["high"] / 1000, color=color, linewidth=1.2, zorder=3)
        axis.scatter(row["x_obs_mw"] / 1000, i, s=17, color=color, linewidth=0, zorder=4)
    axis.set_yticks(range(len(found)), [label for label, _ in found])
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)
    axis.set_ylim(len(found) - 0.5, -0.5)
    axis.set_xlim(-0.85, 0.85)
    axis.set_xticks([-0.62, 0, 0.62], ["−0.62", "0", "+0.62"])
    axis.set_xlabel("Extra need, hot and dry (GW)")
    heading(axis, "d", "Heat and dryness together", shift=-24.5)
    return figure


def fleet_map(axis, outline, regions, table, year):
    regions.plot(ax=axis, color=LAND, edgecolor="white", linewidth=0.7, zorder=1)
    for kind in ("gas", "batteries"):
        part = table[(table["year"] == year) & (table["kind"] == kind) & (table["state"] == "CA")].sort_values("mw", ascending=False)
        x, y = TO_ALBERS.transform(part["lon"].to_numpy(), part["lat"].to_numpy())
        axis.scatter(x, y, s=part["mw"] * BUBBLE / 4, color=COLORS[kind], alpha=0.5 if kind == "gas" else 0.62, edgecolor="white", linewidth=0.35, zorder=7 if kind == "gas" else 8, clip_on=False)
    frame_map(axis, outline)


def figure_5():
    outline, regions = state_outline(), climate_regions()
    fleet, totals = read("n9_fleet"), read("n9_fleet_totals").set_index(["year", "kind"])["in_california_mw"]
    figure = canvas(76)
    norm = mcolors.Normalize(-0.2, 0.2)
    lefts, width, height = (2, 47, 92, 137), 43, 50
    for i, (name, sign, title) in enumerate((("STI", 1, "Getting hotter"), ("SAPEI", -1, "Getting drier"))):
        axis = place(figure, lefts[i], 8, width, height)
        grid = trend_grid(name, sign)
        draw_grid(axis, grid["lat"], grid["lon"], grid["value"], CHANGE, norm)
        lon, lat = np.meshgrid(grid["lon"][1::4], grid["lat"][1::4])
        weak = grid["q"][1::4, 1::4] >= 0.05
        axis.scatter(*TO_ALBERS.transform(lon[weak], lat[weak]), s=0.8, color="#6f6f6f", alpha=0.6, linewidth=0, zorder=5)
        frame_map(axis, outline)
        figure.text((lefts[i] + 0.5) / 180, 1 - 5 / 76, f"{'ab'[i]}   {title}", fontsize=9.5, fontweight="bold")
    bar = place(figure, 16, 62, 60, 2.6)
    show_scale(figure, bar, CHANGE, norm, [-0.2, -0.1, 0, 0.1, 0.2], ["−0.2", "−0.1", "0", "+0.1", "+0.2"], "Trend per decade (standardized units)", orientation="horizontal", extend="max")
    for i, year in enumerate((config.P1_FLEET_YEARS[0], config.P1_FLEET_YEARS[-1])):
        axis = place(figure, lefts[2 + i], 8, width, height)
        fleet_map(axis, outline, regions, fleet, year)
        figure.text((lefts[2 + i] + 0.5) / 180, 1 - 5 / 76, f"{'cd'[i]}   End of {year}", fontsize=9.5, fontweight="bold")
        for j, kind in enumerate(("gas", "batteries")):
            text = f"{NAMES[kind]} {totals[(year, kind)] / 1000:.1f} GW"
            figure.text((lefts[2 + i] + 42) / 180, 1 - (15 + 3.8 * j) / 76, text, fontsize=7.5, ha="right")
    key = place(figure, 96, 59, 82, 14)
    key.set_xlim(0, 82)
    key.set_ylim(0, 14)
    key.set_axis_off()
    for x, kind in ((3, "gas"), (15, "batteries")):
        key.scatter(x, 8.5, s=24, color=COLORS[kind], linewidth=0)
        key.text(x + 2.4, 8.5, NAMES[kind], va="center")
    for x, size in ((41, 100), (53, 500), (69, 1500)):
        key.scatter(x, 8.5, s=size * BUBBLE / 4, facecolor="none", edgecolor=INK, linewidth=0.7)
        key.text(x, 2.6, f"{size:,} MW", ha="center", va="center", fontsize=7)
    return figure


def figure_si2(frame):
    closure = paper_numbers.load_closure(frame.index) / 1000
    table = read("n7_coverage").set_index("year")
    years = list(config.V26_YEARS)
    figure = canvas(82)
    axis = place(figure, 12, 9, 106, 62)
    days = frame.loc[str(years[0])].index.strftime("%m-%d")
    grid = np.array([closure[closure.index.year == year].to_numpy() for year in years])
    norm = mcolors.Normalize(-2, 2)
    axis.pcolormesh(np.arange(len(days) + 1), np.arange(len(years) + 1), grid, cmap=CHANGE, norm=norm, rasterized=True)
    for row, column in zip(*np.nonzero(np.isnan(grid))):
        axis.add_patch(Rectangle((column, row), 1, 1, color=INK, linewidth=0))
    for row in range(1, len(years)):
        axis.axhline(row, color="white", linewidth=1.4)
    axis.set_ylim(len(years), 0)
    axis.set_yticks(np.arange(len(years)) + 0.5, years)
    axis.set_xticks([list(days).index(day) for day in ("06-01", "07-01", "08-01", "09-01")], ["1 June", "1 July", "1 August", "1 September"])
    axis.tick_params(axis="y", length=0)
    axis.spines[:].set_visible(False)
    heading(axis, "a", "Evening closure, day by day")
    axis.add_patch(Rectangle((106, -0.42), 1.6, 0.28, color=INK, linewidth=0, clip_on=False))
    axis.text(108.6, -0.28, "no value", fontsize=7, va="center")
    bar = place(figure, 120, 9, 2.6, 62)
    show_scale(figure, bar, CHANGE, norm, [-2, -1, 0, 1, 2], ["−2", "−1", "0", "+1", "+2"], "Closure (GW)", extend="both")
    side = place(figure, 142, 9, 36, 62)
    place_y = np.arange(len(years)) + 0.5
    side.barh(place_y, table["median_abs_closure_mw"] / 1000, height=0.56, color="#8c8aa3", linewidth=0)
    for y, year in zip(place_y, years):
        side.text(table.loc[year, "median_abs_closure_mw"] / 1000 + 0.03, y, f"{int(table.loc[year, 'valid_evenings'])} evenings", va="center", fontsize=7, color=MUTED)
    side.set_ylim(len(years), 0)
    side.set_yticks([])
    side.set_xlim(0, 2.0)
    side.set_xticks([0, 0.5, 1.0, 1.5])
    side.set_xlabel("Median absolute closure (GW)")
    heading(side, "b", "Size by summer")
    return figure


def regional_values(column="Delta_pct"):
    return pd.read_csv(config.P1_REGIONAL_CSV).pivot(index="Region", columns="Event", values=column)


def figure_si3():
    outline, regions = state_outline(), climate_regions()
    value, q = regional_values(), regional_values("q_value")
    names = pd.read_csv(config.P1_REGION_LABELS_CSV).set_index("Region")["Abbreviation"]
    figure = canvas(82)
    norm = mcolors.Normalize(-5, 5)
    titles = {"Heatwave": "Heat only", "Drought": "Dry only", "Compound": "Hot and dry"}
    for i, event in enumerate(EVENTS):
        axis = place(figure, 8 + i * 59, 8, 52, 60)
        merged = regions.join(value[event].rename("value"))
        merged.plot(ax=axis, color=[CHANGE(norm(v)) for v in merged["value"]], edgecolor="white", linewidth=0.7, zorder=2)
        frame_map(axis, outline)
        chosen = regions.loc[q.index[q[event] < 0.10]]
        if len(chosen):
            chosen.boundary.plot(ax=axis, color=INK, linewidth=1.6, zorder=7)
        for region, (x, y) in label_points(regions).items():
            strong = abs(value.loc[region, event]) > 2.5 and region not in OFFSHORE
            axis.text(x, y, f"{names[region]}\n{signed(value.loc[region, event])}", ha="center", va="center", fontsize=6.5, linespacing=1.0, color="white" if strong else INK, zorder=9)
        figure.text((4 + i * 59) / 180, 1 - 5 / 82, f"{'abc'[i]}   {titles[event]}", fontsize=9.5, fontweight="bold")
    bar = place(figure, 60, 70.5, 60, 2.6)
    show_scale(figure, bar, CHANGE, norm, [-4, -2, 0, 2, 4], ["−4", "−2", "0", "+2", "+4"], "Change in monthly electricity use (%)", orientation="horizontal")
    return figure


def label_points(regions):
    points = regions.geometry.representative_point()
    found = {region: (point.x, point.y) for region, point in points.items()}
    return {**found, **{region: TO_ALBERS.transform(*spot) for region, spot in LABEL_SPOTS.items()}}


FIGURES = {
    "fig1_supply_through_the_day": lambda frame: figure_1(),
    "fig2_every_summer_evening": figure_2,
    "fig3_heat_by_hour_and_summer": lambda frame: figure_3(),
    "fig4_heat_and_dryness": figure_4,
    "fig5_california_maps": lambda frame: figure_5(),
    "si1_supply_all_summers": lambda frame: figure_si1(),
    "si2_closure_and_coverage": figure_si2,
    "si3_regional_consumption": lambda frame: figure_si3(),
}


def captions():
    trend = json.loads(config.P1_TREND_JSON.read_text(encoding="utf-8"))
    regional = json.loads(config.P1_REGIONAL_JSON.read_text(encoding="utf-8"))["Overview"]
    info = json.loads(config.P1_LOG.read_text(encoding="utf-8"))
    totals = read("n9_fleet_totals").set_index(["year", "kind"])["out_of_state_mw"]
    years = trend["Annual trend years (complete calendar years only)"]
    gas = "Gas is gas and unassigned supply: demand minus every other reported source, imports and batteries."
    hot = f"A hot day has a population-weighted daily maximum temperature of {config.R1_HOT_C:.2f} °C or more (the 95th percentile of June to September 1951-2025)."
    contrast = f"The change with heat is the model contrast between {config.R1_HOT_C:.2f} °C and {config.R1_CENTRE_C:.2f} °C, with a separate slope for each summer and controls for season, weekday, holidays, dryness and gas price."
    missing = ", ".join(info["days_without_24_hours"])
    window = info["grids"]["window"]
    texts = {
        "fig1_supply_through_the_day": f"Supply by hour in the summers of 2018, 2022 and 2026; the other summers are in the SI. Columns 1 and 2 are plain means over typical days ({config.R1_TYPICAL_C[0]:.2f} to {config.R1_TYPICAL_C[1]:.2f} °C) and hot days; column 3 is the model contrast, so column 3 is not column 2 minus column 1. {hot} {contrast} {gas} Areas below zero are battery charging, net exports, or, in column 3, sources that give less. Grey: 17:00 to 22:00. The evening values in column 3 are the main estimates. Five days without all 24 hours are left out ({missing}).",
        "fig2_every_summer_evening": f"Mean supply from 17:00 to 22:00 on every summer day of 2018-2026 against the daily maximum temperature. Need is demand minus solar, wind, hydro, nuclear and other steady supply; it is met by gas, imports and batteries, and imports are not shown. Lines are the fitted values of each summer over the temperatures it reached, with the calendar, dryness and gas price at their means of that summer; cool days fall mostly early and late in the season, so many lie below the lines. Dashed: {config.R1_HOT_C:.2f} °C. {gas}",
        "fig3_heat_by_hour_and_summer": f"Change in supply on a hot day by hour and summer (a-c), and its mean from 17:00 to 22:00 with 95% week-block bootstrap intervals (d-f). Outlined: 17:00 to 22:00. Lines and bands in d-f: mean of the nine summers with its 95% t interval. {contrast} {gas}",
        "fig4_heat_and_dryness": f"a, Daily maximum temperature on {info['grids']['hottest_day']}, the hottest day of the sample ({info['grids']['hottest_day_h1_c']:.1f} °C), minus the 1951-2025 mean of that calendar day; values above 16 °C have the darkest colour. b, Precipitation from {window[0]} to {window[1]} as a percentage of the 1951-2025 mean. c, Every evening by temperature and dryness, coloured by need; dashed lines join equal fitted need in a model with an additive dryness effect. Dryness changes little within a summer, so it has only nine separate values. d, Need beyond the sum of the heat and dryness effects, with 95% intervals. Rows 1 to 3 use CAISO wind, EIA wind and the sum of reported supply for the need, with a linear change over the years; row 4 has a step in 2021 in place of the linear change; rows 5 and 6 repeat rows 1 and 4 for 2010-2026 with an earlier supply record and a step in 2018. Dashed: 620 MW, the smallest effect of interest.",
        "fig5_california_maps": f"a, Trend of the monthly Standardized Temperature Index (STI, one month; {years['sti_years_used']}). b, Trend of the {trend['Overview']['sapei_variable'].split('_')[1].rstrip('m')}-month Standardized Antecedent Precipitation Evapotranspiration Index (SAPEI, {years['sapei_years_used']}) with the sign reversed, so that red means drier. Both are trends of annual means over complete calendar years, from monthly indices for January 1951 to August 2026. Dots: q of 0.05 or more after false discovery rate control, drawn for every fourth cell in each direction. c and d, Gas and battery plants in California in the balancing area of the grid operator at the end of 2018 and 2025, with area proportional to nameplate capacity (EIA-860, 2025). Plants of the same balancing area outside California are not drawn or counted: {totals[(2018, 'gas')] / 1000:.1f} GW of gas in both years and {totals[(2025, 'batteries')] / 1000:.1f} GW of batteries in 2025. White lines: climate regions.",
        "si1_supply_all_summers": f"As Fig. 1, for all nine summers. The hot-day means of 2023 rest on two days. {gas}",
        "si2_closure_and_coverage": "a, Closure of the hourly balance (demand minus all reported supply), mean from 17:00 to 22:00, for each day. The colour scale ends at 2 GW. b, Median absolute closure and number of evenings with a complete record out of 122. The clock of the demand series matches the forecast series in every summer (best shift 0 hours).",
        "si3_regional_consumption": f"Change in monthly electricity use by climate region, {regional['period_start'][:4]}-{regional['period_end'][:4]}, in hot months (STI), dry months (SAPEI) and hot and dry months (the joint index SCDHI), against normal months; months of the third group are left out of the first two. The data are monthly electricity use, not evening supply. Black outlines: q below 0.10; only these regions are outlined. Values are the earlier regional results without change.",
    }
    names = json.dumps(list(config.P1_FIGURE_NAMES))
    if json.dumps(list(texts)) != names:
        raise ValueError("a figure has no caption")
    return "".join(f"## {name}\n\n{text}\n\n" for name, text in texts.items())


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=tuple(FIGURES), default=list(FIGURES))
    chosen = parser.parse_args(argv).only
    config.ensure_dirs()
    frame, _, _ = run_summer_2026.combined_frame()
    for name in chosen:
        started = time.monotonic()
        with plt.rc_context(style()):
            run_summer_2026.save_figure(FIGURES[name](frame), config.P1_FIGURE_PATHS[name])
        print(f"[{time.monotonic() - started:5.1f} s] {name}", flush=True)
    atomic.write_text(captions(), config.P1_CAPTIONS_PATH)
    if len(chosen) == len(FIGURES):
        log = {path.name: run_main_results.sha256_of(path) for paths in config.P1_FIGURE_PATHS.values() for path in paths.values()}
        atomic.write_text(json.dumps({"figure_sha256": log, "font": pick_font()}, indent=1) + "\n", config.P1_FIGURE_LOG)


if __name__ == "__main__":
    main()
