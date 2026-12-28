import json

from componergy.daily import config, plotting
from componergy.daily.data import atomic
from componergy.daily.models import paper_numbers
from componergy.daily.supplement_data import FOLDERS

GATE_FIELDS = ("passed", "checks", "numbers", "outcomes_sha256", "hourly_sha256")
MONTHLY_TABLES = tuple(config.MONTHLY_FIGURES_DIR / name for name in (*FOLDERS.values(), "figure_01/figure_01_trend.json"))
DAILY_TABLES = (
    config.CAISO_HOURLY_PATH,
    config.CAISO_R_PATH,
    config.CAISO_DEMAND_PATH,
    config.V26_HOURLY_PATH,
    config.OUTCOMES_DAILY_PATH,
    config.V26_OUTCOMES_PATH,
    config.OUTCOMES_EARLY_PATH,
    config.CONTROLS_DAILY_PATH,
    config.GAS_PRICE_PATH,
    config.INDICES_DAILY_PATH,
    *config.F1_MONTHLY_PATHS.values(),
)
INPUTS = (*DAILY_TABLES, *config.REL_SMALL_PATHS, *MONTHLY_TABLES)


def missing_inputs():
    return [path for path in INPUTS if not path.exists()]


def check_records(grids):
    gate = json.loads(config.V26_GATE_LOG.read_text(encoding="utf-8"))
    clocks = json.loads(config.OUTCOMES_LOG.read_text(encoding="utf-8"))["clock_hourly_changes"]
    return {"gate": {name: gate[name] for name in GATE_FIELDS}, "outcomes": {"clock_hourly_changes": clocks}, "grids": grids}


def build_small_tables(frame):
    info = paper_numbers.grid_info(frame)
    outline = plotting.original_outline()[["STUSPS", "NAME", "geometry"]]
    atomic.write_text(outline.to_json(drop_id=True), config.REL_OUTLINE_PATH)
    atomic.write_text(plotting.original_regions()[["Region", "geometry"]].to_json(drop_id=True), config.REL_REGIONS_PATH)
    atomic.write_csv(paper_numbers.original_fleet(), config.REL_FLEET_PATH, index=False)
    atomic.write_csv(paper_numbers.original_grids(info).astype("float64"), config.REL_GRIDS_PATH, index=False)
    atomic.write_text(json.dumps(check_records(info), indent=1) + "\n", config.REL_CHECKS_PATH)
