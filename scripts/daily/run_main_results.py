import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from componergy.daily import config
from componergy.daily.data import atomic
from componergy.daily.models import main_results

STYLE = {
    "gas": {"color": "#d55e00", "marker": "o", "label": "Gas"},
    "imports": {"color": "#0072b2", "marker": "s", "label": "Imports"},
    "batteries": {"color": "#009e73", "marker": "^", "label": "Batteries"},
}
OFFSET = {"gas": -0.14, "imports": 0.0, "batteries": 0.14}
INK = "#222222"
MUTED = "#666666"
RC = {
    "font.family": "serif",
    "font.serif": ["Cambria", "Caladea", "DejaVu Serif"],
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
}


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_figure(table):
    with plt.rc_context(RC):
        figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True, layout="constrained")
        for source, style in STYLE.items():
            rows = table[table["source"] == source].sort_values("year")
            line = {"color": style["color"], "marker": style["marker"], "markersize": 5, "linewidth": 1.8, "markeredgecolor": "white", "markeredgewidth": 0.7}
            axes[0].plot(rows["year"], rows["typical_evening_mw"] / 1000, label=style["label"], **line)
            place = rows["year"] + OFFSET[source]
            axes[1].vlines(place, rows["low"] / 1000, rows["high"] / 1000, color=style["color"], linewidth=1.3, zorder=4)
            axes[1].plot(place, rows["contrast_mw"] / 1000, label=style["label"], **{**line, "markersize": 4, "linewidth": 1.0, "markeredgewidth": 0})
        titles = ("(a) Mean supply on typical evenings", "(b) Added supply on a hot evening")
        labels = ("GW, 17:00 to 22:00", "GW, 33.86 °C against 29.15 °C")
        for axis, title, label in zip(axes, titles, labels):
            axis.axhline(0, color=MUTED, linewidth=0.8)
            axis.set_title(title, loc="left", fontsize=9.5)
            axis.set_ylabel(label)
            axis.set_xlabel("Summer")
            axis.set_xticks(config.R1_YEARS)
            axis.grid(axis="y", color="#e4e4e4", linewidth=0.6)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
        figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    return figure


def save_figure(figure):
    for kind, path in config.R1_FIGURE_PATHS.items():
        tmp_path = path.with_name(path.name + ".tmp")
        options = {"metadata": {"CreationDate": None}} if kind == "pdf" else {"dpi": 300}
        figure.savefig(tmp_path, format=kind, **options)
        tmp_path.replace(path)
    plt.close(figure)


def run(progress=lambda message: None):
    config.ensure_dirs()
    tables, info = main_results.run(progress)
    for name, path in config.R1_TABLE_PATHS.items():
        atomic.write_csv(tables[name], path, index=False, float_format="%.6f")
    save_figure(draw_figure(tables["f1_data"]))
    inputs = (config.OUTCOMES_DAILY_PATH, config.CONTROLS_DAILY_PATH, config.INDICES_DAILY_PATH, config.CAISO_HOURLY_PATH, config.CAISO_R_PATH)
    info["input_sha256"] = {p.name: sha256_of(p) for p in inputs}
    info["table_sha256"] = {p.name: sha256_of(p) for p in config.R1_TABLE_PATHS.values()}
    atomic.write_text(json.dumps(info, indent=1) + "\n", config.R1_LOG)
    return tables, info


def main():
    started = time.monotonic()
    tables, info = run(lambda message: print(f"[{time.monotonic() - started:6.1f} s] {message}", flush=True))
    for name, table in tables.items():
        print(f"[{name}]")
        print(table.to_string(index=False, float_format="{:.3f}".format))
    print(f"[info] {json.dumps({k: v for k, v in info.items() if not k.endswith('sha256')})}")


if __name__ == "__main__":
    main()
