import contextlib

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from pyproj import Transformer

from componergy.daily import config

MM = 1 / 25.4
WIDTH = 180
MAX_HEIGHT = 225
TEXT, SMALL, LETTER = 8.5, 8, 11
FONTS = ("Arial", "Helvetica", "Liberation Sans")
INK, MUTED, AXIS = "#14142B", "#55586A", "#6B6E80"
SHADE, GRID, LAND = "#E4E7EF", "#E6E8EF", "#EEF0F5"
COLORS = {"steady": "#9AA3B2", "wind": "#CDEBF7", "hydro": "#3E8EDE", "solar": "#FFDD3C", "imports": "#27306F", "batteries": "#10C4B0", "gas": "#DC1C64"}
NAMES = {"gas": "Gas", "batteries": "Batteries", "imports": "Imports", "solar": "Solar", "hydro": "Hydro", "wind": "Wind", "steady": "Nuclear and other steady"}
STACK = ("steady", "wind", "hydro", "solar", "imports", "batteries", "gas")
MARKERS = {"gas": "o", "imports": "D", "batteries": "s"}
MONTHS = {
    "Heatwave": {"label": "Hot", "color": "#DC1C64", "hatch": "////", "marker": "o"},
    "Drought": {"label": "Dry", "color": "#BDA8F7", "hatch": "....", "marker": "s"},
    "Compound": {"label": "Hot and dry", "color": "#35063E", "hatch": "xxxx", "marker": "D"},
}
ALBERS = "EPSG:3310"
TO_ALBERS = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True)
DASHES = (0, (3, 2))


def ramp(name, stops):
    return LinearSegmentedColormap.from_list(name, stops)


HOT = ramp("hot", ["#FFF4F8", "#FF9CC0", "#E8256E", "#8C0F5E", "#35063E"])
DRY = ramp("dry", ["#F6F3FF", "#BDA8F7", "#7C4DE3", "#43209F", "#190848"])
ANOM = ramp("anom", [(0, "#1489CC"), (0.25, "#8FDCF2"), (0.5, "#FFFFFF"), (0.68, "#FF7BAA"), (0.85, "#CF1160"), (1, "#47063D")])
IMPM = ramp("imports", ["#F7F9FF", "#A9B9F0", "#5468C8", "#27306F", "#0C1036"])
BATM = ramp("batteries", [(0, "#FFC400"), (0.25, "#FFE788"), (0.5, "#FFFFFF"), (0.65, "#7FE5D8"), (0.82, "#0FA596"), (1, "#003F45")])
YEAR = ramp("year", ["#A6E8DA", "#35BECB", "#2B79D6", "#4430A8", "#1A0A4A"])
CHG = ramp("change", [(0, "#1489CC"), (0.2, "#FFFFFF"), (0.4, "#FF8AB4"), (0.6, "#E0266E"), (0.8, "#850D58"), (1, "#2E0536")])
CLOSURE = ramp("closure", [(0, "#141C55"), (0.25, "#3E8EDE"), (0.5, "#FFFFFF"), (0.75, "#FF9CC0"), (1, "#DC1C64")])
WARMTH = ramp("warmth", [(0, "#1C9BD8"), (0.44, "#FFFFFF"), (0.65, "#FF7BAA"), (0.82, "#CF1160"), (1, "#47063D")])
WETDRY = ramp("wetdry", [(0, "#1C9BD8"), (0.5, "#FFFFFF"), (0.75, "#9C7AF0"), (1, "#2A0F7A")])


def cut(cmap, low, high, centre=0.0):
    reach = max(high - centre, centre - low)
    ends = 0.5 + (np.array([low, high]) - centre) / (2 * reach)
    return LinearSegmentedColormap.from_list(f"{cmap.name}_cut", cmap(np.linspace(*ends, 512)), N=512)


def pick_font():
    for path in font_manager.findSystemFonts():
        if "arial" in path.lower() or "helvetica" in path.lower() or "liberationsans" in path.lower():
            font_manager.fontManager.addfont(path)
    known = {entry.name for entry in font_manager.fontManager.ttflist}
    return next(name for name in FONTS if name in known)


def style():
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [pick_font()],
        "font.size": TEXT,
        "axes.labelsize": TEXT,
        "xtick.labelsize": TEXT,
        "ytick.labelsize": TEXT,
        "legend.fontsize": TEXT,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "axes.labelpad": 2,
        "text.color": INK,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "hatch.linewidth": 0.6,
        "pdf.fonttype": 42,
    }


@contextlib.contextmanager
def styled():
    with plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(style())
        yield


def number(value, digits=0):
    return f"{value:.{digits}f}".replace("-", "−")


def signed(value, digits=1):
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text.replace("-", "−")


class Page:
    def __init__(self, height):
        if height > MAX_HEIGHT:
            raise ValueError(f"the page is {height} mm high")
        self.height = height
        self.figure = plt.figure(figsize=(WIDTH * MM, height * MM))
        self.scales = []
        self.plotted = {}

    def axes(self, left, top, width, height, **options):
        return self.figure.add_axes([left / WIDTH, 1 - (top + height) / self.height, width / WIDTH, height / self.height], **options)

    def text(self, left, top, text, **options):
        return self.figure.text(left / WIDTH, 1 - top / self.height, text, **options)

    def letter(self, left, top, text):
        return self.text(left, top, text, weight="bold", fontsize=LETTER, va="baseline")

    def bar(self, box, cmap, norm, ticks, labels, title, values, name=None, pad=2):
        axis = self.axes(*box)
        found = np.asarray(values, dtype=float)
        found = found[np.isfinite(found)]
        slack = 1e-3 * (norm.vmax - norm.vmin)
        below, above = found.min() < norm.vmin - slack, found.max() > norm.vmax + slack
        extend = {(True, True): "both", (True, False): "min", (False, True): "max", (False, False): "neither"}[(bool(below), bool(above))]
        orientation = "vertical" if box[3] > box[2] else "horizontal"
        bar = self.figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=axis, orientation=orientation, extend=extend, ticks=ticks)
        bar.outline.set_edgecolor(AXIS)
        bar.outline.set_linewidth(0.5)
        (axis.set_yticklabels if orientation == "vertical" else axis.set_xticklabels)(labels)
        axis.tick_params(length=0, labelsize=SMALL)
        bar.set_label(title, labelpad=pad)
        bar.solids.set_rasterized(True)
        low, high = np.quantile(found, [0.02, 0.98])
        self.scales.append({"bar": " ".join((name or title).split()), "p2": float(low), "p98": float(high), "min": float(found.min()), "max": float(found.max()), "from": float(norm.vmin), "to": float(norm.vmax), "arrows": extend})
        return bar


def save(page, paths):
    for kind, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + ".tmp")
        options = {"metadata": {"CreationDate": None}, "dpi": 600} if kind == "pdf" else {"dpi": 300}
        page.figure.savefig(tmp_path, format=kind, **options)
        tmp_path.replace(path)
    plt.close(page.figure)


def original_outline():
    states = gpd.read_file(config.P1_STATE_PATH)
    return states[states["STUSPS"] == "CA"].to_crs(ALBERS)


def original_regions():
    return gpd.read_file(config.P1_REGIONS_PATH).to_crs(ALBERS)


def state_outline():
    return gpd.read_file(config.REL_OUTLINE_PATH) if config.REL_OUTLINE_PATH.exists() else original_outline()


def climate_regions():
    regions = gpd.read_file(config.REL_REGIONS_PATH) if config.REL_REGIONS_PATH.exists() else original_regions()
    return regions.set_index("Region")


def edges(centres):
    half = np.diff(centres) / 2
    return np.concatenate([[centres[0] - half[0]], centres[:-1] + half, [centres[-1] + half[-1]]])


def draw_grid(axis, table, column, cmap, norm, outline):
    wide = table.pivot(index="latitude", columns="longitude", values=column)
    x, y = TO_ALBERS.transform(*np.meshgrid(edges(wide.columns.to_numpy()), edges(wide.index.to_numpy())))
    mesh = axis.pcolormesh(x, y, wide.to_numpy(), cmap=cmap, norm=norm, rasterized=True)
    rings = Path.make_compound_path(*[Path(np.asarray(part.exterior.coords)) for part in outline.geometry.iloc[0].geoms])
    mesh.set_clip_path(PathPatch(rings, transform=axis.transData))
    frame_map(axis, outline)
    return mesh


def frame_map(axis, outline):
    outline.boundary.plot(ax=axis, color=INK, linewidth=0.7, zorder=6)
    x0, y0, x1, y1 = outline.total_bounds
    axis.set_xlim(x0 - 10000, x1 + 10000)
    axis.set_ylim(y0 - 10000, y1 + 10000)
    axis.set_aspect("equal")
    axis.set_axis_off()


def heat_map(axis, values, cmap, norm, columns=None, rows=None, lines=None):
    values = np.ma.masked_invalid(np.asarray(values, dtype=float))
    columns = np.arange(values.shape[1] + 1) if columns is None else columns
    rows = np.arange(values.shape[0] + 1) if rows is None else rows
    options = {"rasterized": True} if lines is None else {"edgecolor": "white", "linewidth": lines}
    mesh = axis.pcolormesh(columns, rows, values, cmap=cmap, norm=norm, **options)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    return mesh


def luminance(color):
    channel = np.asarray(to_rgb(color))
    linear = np.where(channel <= 0.04045, channel / 12.92, ((channel + 0.055) / 1.055) ** 2.4)
    return float(linear @ [0.2126, 0.7152, 0.0722])


def lightness(color):
    value = luminance(color)
    return 116 * value ** (1 / 3) - 16 if value > 216 / 24389 else value * 24389 / 27


def text_on(color):
    return "white" if lightness(color) < 58 else INK


def visible_texts(figure):
    figure.canvas.draw()
    return [text for text in figure.findobj(matplotlib.text.Text) if text.get_visible() and text.get_text().strip()]
