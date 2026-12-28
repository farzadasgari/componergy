from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]

DATA_DAILY = REPO_ROOT / "data" / "daily"
DATA_RAW = DATA_DAILY / "raw"
DATA_INTERMEDIATE = DATA_DAILY / "intermediate"
DATA_PROCESSED = DATA_DAILY / "processed"

OUTPUTS_DAILY = REPO_ROOT / "outputs" / "daily"
OUT_TABLES = OUTPUTS_DAILY / "tables"
OUT_FIGURES = OUTPUTS_DAILY / "figures"
OUT_LOGS = OUTPUTS_DAILY / "logs"

DOCS_DAILY = REPO_ROOT / "docs" / "daily"
PREREG_PATH = REPO_ROOT / "prereg" / "PREREG.md"
DOWNLOAD_MANIFEST_PATH = DOCS_DAILY / "download_manifest.json"

CONSUMPTION_XLSX = REPO_ROOT / "data" / "raw" / "electricity" / "county_electricity_consumption_2008-2024.xlsx"

EIA930_RAW_DIR = DATA_RAW / "eia930"
EIA930_CISO_PATH = DATA_INTERMEDIATE / "eia930_ciso_rows.csv"
EIA930_ROBOTS_LOG = OUT_LOGS / "s1f_robots.json"
EIA930_LOG = OUT_LOGS / "s1f_eia930.json"

CAISO_RAW_DIR = DATA_RAW / "caiso"
CAISO_ROBOTS_LOG = OUT_LOGS / "s1g_robots.json"
CAISO_PROBE_LOG = OUT_LOGS / "s1g_probe.json"
CAISO_BULK_LOG = OUT_LOGS / "s1g_download.json"
CAISO_CHECKS_LOG = OUT_LOGS / "s1g_checks.json"
CAISO_HOURLY_PATH = DATA_PROCESSED / "caiso_fuel_hourly.csv"
CAISO_HYDRO_FILL_PATH = DATA_PROCESSED / "caiso_hydro_fill.csv"
CAISO_DEMAND_PATH = DATA_PROCESSED / "caiso_demand_hourly.csv"
CAISO_R_PATH = DATA_PROCESSED / "caiso_r_hourly.csv"
CAISO_DEMAND_PROBE_LOG = OUT_LOGS / "s1g_probe_demand.json"
CAISO_PHASE_D_LOG = OUT_LOGS / "s1g_phase_d.json"
CAISO_PHASE_D_REPORT = OUT_TABLES / "caiso_phase_d_report.md"

CAISO_EARLY_RAW_DIR = CAISO_RAW_DIR / "renewables_watch"
CAISO_EARLY_ROBOTS_LOG = OUT_LOGS / "s1i_robots.json"
CAISO_EARLY_PROBE_LOG = OUT_LOGS / "s1i_probe.json"
CAISO_EARLY_ARCHIVE_DIR = CAISO_EARLY_RAW_DIR / "archive"
CAISO_EARLY_GITHUB_DIR = CAISO_EARLY_RAW_DIR / "github"
CAISO_EARLY_LISTING_PATH = CAISO_EARLY_RAW_DIR / "archive_cdx_listing.txt"
CAISO_EARLY_CAPTURES_PATH = CAISO_EARLY_RAW_DIR / "archive_cdx_captures.txt"
S1J_ROBOTS_LOG = OUT_LOGS / "s1j_robots.json"
S1J_DOWNLOAD_LOG = OUT_LOGS / "s1j_download.json"
S1J_CHECKS_LOG = OUT_LOGS / "s1j_checks.json"

S3A_POOL_PATH = DATA_PROCESSED / "s3a_pool.npz"
S3A_RESULTS_PATH = OUT_TABLES / "s3a_results.csv"
S3A_QUALIFICATION_PATH = OUT_TABLES / "s3a_qualification.csv"
S3A_MDE_PATH = OUT_TABLES / "s3a_mde.csv"
S3A_X1_PATH = OUT_TABLES / "s3a_x1.csv"
S3A_X2_PATH = OUT_TABLES / "s3a_x2.csv"
S3A_POOL_LOG = OUT_LOGS / "s3a_pool.json"
S3A_LOG = OUT_LOGS / "s3a_simulation.json"
S3A_X2_LOG = OUT_LOGS / "s3a_x2.json"

S3B_CANDIDATES = ("C0", "C1", "C2", "C3", "C4", "C5")
S3B_POOL_PATHS = {name: DATA_PROCESSED / f"s3b_pool_{name}.npz" for name in S3B_CANDIDATES}
S3B_SCORES_PATH = OUT_TABLES / "s3b_scores.csv"
S3B_RESULTS_PATH = OUT_TABLES / "s3b_results.csv"
S3B_QUALIFICATION_PATH = OUT_TABLES / "s3b_qualification.csv"
S3B_MDE_PATH = OUT_TABLES / "s3b_mde.csv"
S3B_X1_PATH = OUT_TABLES / "s3b_x1.csv"
S3B_CALIBRATION_PATH = OUT_TABLES / "s3b_calibration.csv"
S3B_POOL_LOG = OUT_LOGS / "s3b_pool.json"
S3B_LOG = OUT_LOGS / "s3b_simulation.json"

CDEC_TOTAL_PATH = DATA_PROCESSED / "cdec_storage_total.csv"
CDEC_BASELINE_PATH = DATA_PROCESSED / "cdec_baseline.json"
MONTHLY_CLIMATE_PATH = REPO_ROOT / "data" / "processed" / "california_monthly_climate.nc"
MONTHLY_INDICES_PATH = REPO_ROOT / "data" / "processed" / "california_monthly_indices.nc"
INDICES_DAILY_PATH = DATA_PROCESSED / "indices_daily.csv"
INDICES_RB_PATH = DATA_PROCESSED / "indices_rb_daily.csv"
INDICES_PARAMS_PATH = DATA_PROCESSED / "indices_params.json"
INDICES_SUMMARY_PATH = OUT_TABLES / "indices_summary.csv"
INDICES_FIGURE_PATH = OUT_FIGURES / "indices_overview.png"
INDICES_LOG = OUT_LOGS / "s2_indices.json"
CAISO_ALIGNMENT_PATH = OUT_TABLES / "caiso_alignment_periods.csv"
OUTCOMES_DAILY_PATH = DATA_PROCESSED / "outcomes_daily.csv"
CONTROLS_DAILY_PATH = DATA_PROCESSED / "controls_daily.csv"
GAS_PRICE_PATH = DATA_PROCESSED / "henry_hub_daily.csv"
OUTCOMES_EARLY_PATH = DATA_PROCESSED / "outcomes_early_daily.csv"
OUTCOMES_COVERAGE_PATH = OUT_TABLES / "s1h_outcomes_coverage.csv"
OUTCOMES_LOG = OUT_LOGS / "s1h_outcomes.json"
DESIGN_SUMMERS_D1_PATH = OUT_TABLES / "s1h_design_summers_D1.csv"
DESIGN_SUMMERS_D5_PATH = OUT_TABLES / "s1h_design_summers_D5.csv"
DESIGN_TREND_PATH = OUT_TABLES / "s1h_design_trend.csv"
DESIGN_TYPICAL_PATH = OUT_TABLES / "s1h_design_typical.csv"
DESIGN_LOG = OUT_LOGS / "s1h_design_support.json"
HEAT_ERROR_PATH = OUT_TABLES / "s1h_u1_forecast_error.csv"
HEAT_SHAPE_PATH = OUT_TABLES / "s1h_u2_shape.csv"
HEAT_CONTRAST_PATH = OUT_TABLES / "s1h_u3_contrast.csv"
HEAT_DRIFT_PATH = OUT_TABLES / "s1h_u4_drift.csv"
HEAT_NOISE_PATH = OUT_TABLES / "s1h_u5_noise.csv"
HEAT_AUTOCORR_PATH = OUT_TABLES / "s1h_u5_autocorrelation.csv"
HEAT_MEASUREMENT_PATH = OUT_TABLES / "s1h_u6_measurement.csv"
HEAT_LOG = OUT_LOGS / "s1h_heat_only.json"

SEASON_MONTHS = (6, 7, 8, 9)

BASELINE_START_YEAR = 1951
BASELINE_END_YEAR = 2025
HOLDOUT_YEAR = 2026
HOLDOUT_END = "2026-09-30"

SEED_RESAMPLING = 42
SEED_COPULA = 0

LOCAL_TZ = "America/Los_Angeles"
EVENING_START_HOUR = 17
EVENING_END_HOUR = 21

CDD_BASE_C = 18.3
CDD_BASE_SENSITIVITY_C = 19.4

HEAT_REF_PCT = 0.95
DRYNESS_REF_PCT = 0.90
CENTER_PCT = 0.50
TYPICAL_LOW_PCT = 0.25
TYPICAL_HIGH_PCT = 0.75

CLIM_WINDOW_DAYS = 15

S3A_POOL_YEARS = tuple(range(2018, 2026))
S3A_YEARS = tuple(range(2018, 2027))
S3A_LONG_YEARS = tuple(range(2010, 2027))
S3A_LINK_YEARS = (2016, 2017)
S3A_SOURCE_STEP_YEAR = 2018
S3A_SLOPE_STEP_YEAR = 2021
S3A_SLOPE_STEP = 124.0
S3A_DRIFT = 15.5
S3A_TAU = 44.0
S3A_LEVEL_SD = 693.0
S3A_HEAT_CONSTANTS = {"median": 29.150, "p25": 27.107, "p75": 31.037, "p95": 33.860}
S3A_K = 6.627
S3A_K_TOLERANCE = 0.01
SESOI_MW = 620.0

S3B_TERMS = {
    "C0": (),
    "C1": ("lag",),
    "C2": ("lag", "night"),
    "C3": ("season_year",),
    "C4": ("lag", "night", "season_year"),
    "C5": ("lag", "night", "season_year", "trend"),
}
S3B_SPLINE_DF = 2
S3B_TREND_CENTRE_DAY = 213
S3B_SCORE_TOLERANCE = 0.05
S3B_LEVEL_SD = 1573.0
S3B_STEP_YEARS = 8
S3B_REAL_DRIFT_SE = 11.34

WSIHIST_PRIMARY_PATH = DATA_PROCESSED / "wsihist_primary.csv"

S3C_CONTROLS = "C2"
S3C_BASE_CONTROLS = "C0"
S3C_POOL_PATHS = {name: DATA_PROCESSED / f"s3c_pool_{name}.npz" for name in ("O4", "O6")}
S3C_POOL_LOG = OUT_LOGS / "s3c_pool.json"
S3C_DRYNESS_PATH = OUT_TABLES / "s3c_dryness_check.csv"
S3C_DRYNESS_LOG = OUT_LOGS / "s3c_dryness_check.json"
S3C_SYNTHETIC_DAILY_PATH = OUT_TABLES / "s3c_synthetic_daily.csv"
S3C_SYNTHETIC_HOURLY_PATH = OUT_TABLES / "s3c_synthetic_hourly.csv"
S3C_REHEARSAL_PATH = OUT_TABLES / "s3c_rehearsal.csv"
S3C_PRECISION_PATH = OUT_TABLES / "s3c_precision.csv"
S3C_FAULTS_PATH = OUT_TABLES / "s3c_faults.csv"
S3C_REHEARSAL_LOG = OUT_LOGS / "s3c_rehearsal.json"
S3C_SUMMERS = S3A_YEARS
S3C_EARLY_YEARS = tuple(range(2010, 2018))
S3C_DRIFT_STEP_YEAR = 2021
S3C_EXCLUDED_SUMMERS = (2020, 2021, 2022, 2023)
S3C_HAC_LAGS = 14
S3C_BATTERY_HYBRID_UNTIL = "2023-02-01"
S3C_EVENT_DAYS = ("2020-08-14", "2022-09-06")
S3C_EVENT_SHARE = 0.05
S3C_COVERAGE_DAYS = 110
S3C_VC1_RANGE_MW = (3000.0, 10200.0)
S3C_SUM_TOLERANCE_MW = 0.01
S3C_CLOSURE_LIMIT_MW = 3000.0
S3C_SHARES = {"O2": 0.6, "O4": 0.3, "O6": 0.1}
S3C_TRUTHS_MW = (-1240.0, -620.0, 0.0, 620.0, 1240.0)
S3C_CHANGE_MW = {"O2": -2000.0, "O4": 0.0, "O6": 2000.0}
S3C_FRAMES = 500

R1_TABLE_NAMES = (
    "t1_summers",
    "t1_mean",
    "t2_change",
    "t3_levels",
    "t4_interaction",
    "t4_leave_one_out",
    "t5_dryness",
    "t5_leave_one_out",
    "t6_hours",
    "t7_robustness",
    "t7_summers",
    "t8_known_answer",
    "f1_data",
)
R1_TABLE_PATHS = {name: OUT_TABLES / f"r1_{name}.csv" for name in R1_TABLE_NAMES}
R1_LOG = OUT_LOGS / "r1_main_results.json"
R1_FIGURE_PATHS = {kind: OUT_FIGURES / f"r1_f1_shift_to_batteries.{kind}" for kind in ("pdf", "png")}
R1_YEARS = tuple(range(2018, 2026))
R1_CENTRE_C = S3A_HEAT_CONSTANTS["median"]
R1_HOT_C = S3A_HEAT_CONSTANTS["p95"]
R1_TYPICAL_C = (S3A_HEAT_CONSTANTS["p25"], S3A_HEAT_CONSTANTS["p75"])
R1_STEP_YEAR = 2021
R1_SPLINE_DF = 4
R1_SUMMER_SEASON_DF = 5
R1_BOOTSTRAP_DRAWS = 999
R1_BLOCK_DAYS = 7
R1_HOURS = tuple(range(12, 24))
R1_HOUR_YEARS = (2024, 2025)
R1_LATE_HOURS = (18, 19, 20)
R1_BATTERY_YEARS = tuple(range(2021, 2026))

V26_FIRST = "2026-06-01"
V26_LAST = "2026-09-30"
V26_YEARS = (*R1_YEARS, HOLDOUT_YEAR)
V26_HOUR_YEARS = (2024, 2025, 2026)
V26_LATE_HOURS = (19, 20, 21)
V26_PREDICTIONS_PATH = DOCS_DAILY / "predictions_2026.md"
V26_PREDICTIONS_SHA256 = "f4b49f43b5a9f92fb4eaa9406e71ae09edd628d468d1b96482e7100c50e7946e"
V26_ROBOTS_LOG = OUT_LOGS / "v26_robots.json"
V26_DOWNLOAD_LOG = OUT_LOGS / "v26_download.json"
V26_GATE_LOG = OUT_LOGS / "v26_gate.json"
V26_RESULTS_LOG = OUT_LOGS / "v26_results.json"
V26_EIA_PATH = DATA_INTERMEDIATE / "v26_eia930_ciso_rows.csv"
V26_HOURLY_PATH = DATA_PROCESSED / "v26_caiso_hourly.csv"
V26_OUTCOMES_PATH = DATA_PROCESSED / "v26_outcomes_daily.csv"
V26_MIN_EVENINGS = 116
V26_MAX_CLOSURE_MW = 700.0
V26_SHARE_LIMIT = 0.8
V26_BATTERY_LIMIT_MW = 1000.0
V26_FIGURE_PATHS = {
    name: {kind: OUT_FIGURES / f"v26_{name}.{kind}" for kind in ("pdf", "png")} for name in ("f1_shift_to_batteries", "f2_contrast_by_hour")
}

P1_TABLE_NAMES = (
    "n1_levels",
    "n1_plain_means",
    "n2_need_split",
    "n3_batteries",
    "n3_use_ratio",
    "n4_long_record",
    "n4_leave_one_out",
    "n5_threshold",
    "n6_wind_gap",
    "n6_wind_gap_weeks",
    "n6_wind_break",
    "n7_coverage",
    "n8_hours",
    "n8_evening_check",
    "n9_fleet",
    "n9_fleet_totals",
    "n9_no_area",
    "f1_day_means",
    "f2_lines",
    "f4_need_surface",
    "f4_grids",
)
P1_TABLE_PATHS = {name: OUT_TABLES / f"p1_{name}.csv" for name in P1_TABLE_NAMES}
P1_LOG = OUT_LOGS / "p1_paper_numbers.json"
P1_FIGURE_LOG = OUT_LOGS / "p1_paper_figures.json"
P1_CAPTIONS_PATH = OUT_FIGURES / "p1_captions.md"
P1_FIGURE_NAMES = (
    "fig1_supply_through_the_day",
    "fig2_every_summer_evening",
    "fig3_heat_by_hour_and_summer",
    "fig4_heat_and_dryness",
    "fig5_california_maps",
    "si1_supply_all_summers",
    "si2_closure_and_coverage",
    "si3_regional_consumption",
)
P1_FIGURE_PATHS = {name: {kind: OUT_FIGURES / f"p1_{name}.{kind}" for kind in ("pdf", "png")} for name in P1_FIGURE_NAMES}
P1_BATTERY_YEARS = tuple(range(2021, 2027))
P1_LATE_START_HOUR = 19
P1_THRESHOLDS = {"p90": 0.90, "p95": 0.95, "p99": 0.99}
P1_WIND_YEARS = (2025, 2026)
P1_FLEET_YEARS = (2018, 2021, 2025)
P1_DAY_YEARS = (2018, 2022, 2026)
P1_TREND_CSV = REPO_ROOT / "figures" / "figure_01" / "figure_01_gridded_trends.csv"
P1_TREND_JSON = REPO_ROOT / "figures" / "figure_01" / "figure_01_trend.json"
P1_REGIONAL_CSV = REPO_ROOT / "figures" / "figure_04" / "figure_04_event_composites.csv"
P1_REGIONAL_JSON = REPO_ROOT / "figures" / "figure_04" / "figure_04_zonal_consumption.json"
P1_REGION_LABELS_CSV = REPO_ROOT / "figures" / "figure_04" / "figure_04_region_abbreviations.csv"
P1_REGIONS_PATH = REPO_ROOT / "data" / "raw" / "boundaries" / "california_climate_regions" / "climate_regions.geojson"
P1_STATE_PATH = REPO_ROOT / "data" / "raw" / "boundaries" / "california" / "cb_2020_us_state_500k" / "cb_2020_us_state_500k.shp"

F1_MIN_RATIO = 0.90
F1_ROBUSTNESS_PATH = OUT_TABLES / "f1_robustness.csv"
F1_ROBUSTNESS_SUMMERS_PATH = OUT_TABLES / "f1_robustness_summers.csv"
F1_FIGURE_DIR = OUT_FIGURES / "final"
F1_CHECK_DIR = F1_FIGURE_DIR / "checks"
F1_SOURCE_DIR = OUTPUTS_DAILY / "source_data"
F1_CAPTIONS_SOURCE = DOCS_DAILY / "figure_captions.md"
F1_CAPTIONS_PATH = F1_FIGURE_DIR / "captions.md"
F1_MAIN_LOG = OUT_LOGS / "f1_main_figures.json"
F1_SUPPLEMENT_LOG = OUT_LOGS / "f1_supplement_figures.json"
F1_MAIN_NAMES = (
    "fig1_climate_and_fleet",
    "fig2_nine_summers_by_hour",
    "fig3_supply_through_the_day",
    "fig4_every_summer_evening",
    "fig5_heat_by_hour_and_summer",
    "fig6_heat_and_dryness",
    "si1_supply_all_summers",
    "si2_closure_and_coverage",
)
F1_SUPPLEMENT_NAMES = (
    "si3_monthly_trends",
    "si4_latitude_by_year",
    "si5_longitude_by_year",
    "si6_six_sites",
    "si7_generation_mix",
    "si8_fossil_and_hydro",
    "si9_regional_demand",
    "si10_regions_over_time",
    "si11_sectors",
    "si12_high_demand_overlap",
)
F1_FIGURE_NAMES = (*F1_MAIN_NAMES, *F1_SUPPLEMENT_NAMES)
F1_FIGURE_PATHS = {name: {kind: F1_FIGURE_DIR / f"{name}.{kind}" for kind in ("pdf", "png")} for name in F1_FIGURE_NAMES}
F1_MONTHLY_PATHS = {name: DATA_PROCESSED / f"f1_monthly_{name}.csv" for name in ("cells", "mix", "regions")}
MONTHLY_FIGURES_DIR = REPO_ROOT / "figures"

REL_VERSION = "2.0.0"
REL_OUTLINE_PATH = DATA_PROCESSED / "rel_state_outline.geojson"
REL_REGIONS_PATH = DATA_PROCESSED / "rel_climate_regions.geojson"
REL_FLEET_PATH = DATA_PROCESSED / "rel_fleet_units.csv"
REL_GRIDS_PATH = DATA_PROCESSED / "rel_climate_grids.csv"
REL_CHECKS_PATH = DATA_PROCESSED / "rel_checks.json"
REL_SMALL_PATHS = (REL_OUTLINE_PATH, REL_REGIONS_PATH, REL_FLEET_PATH, REL_GRIDS_PATH, REL_CHECKS_PATH)
REL_README_SOURCE = DOCS_DAILY / "data_package_readme.md"
REL_ZIP_PATH = OUTPUTS_DAILY / "release" / f"componergy_data_v{REL_VERSION}.zip"

EIA930_DEMAND_START = "2015-07-01"
EIA930_SOURCE_START = "2018-07-01"

PREREG_HASH = None


def ensure_dirs():
    for d in (
        DATA_RAW,
        DATA_INTERMEDIATE,
        DATA_PROCESSED,
        OUT_TABLES,
        OUT_FIGURES,
        OUT_LOGS,
        DOCS_DAILY,
    ):
        d.mkdir(parents=True, exist_ok=True)


def season_mask(index):
    return np.isin(index.month, SEASON_MONTHS)
