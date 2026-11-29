import json

import geopandas as gpd

from componergy.daily import config
from componergy.daily.data import atomic, fetch

URL = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/2/query"
PARAMS = {
    "where": "huc4 IN ('1802','1803','1804')",
    "outFields": "huc4,name,areaacres,states",
    "returnGeometry": "true",
    "outSR": "4326",
    "geometryPrecision": "5",
    "f": "geojson",
}
RAW_PATH = config.DATA_RAW / "wbd" / "huc4_1802_1804_raw.geojson"
MASK_PATH = config.DATA_INTERMEDIATE / "huc4_ca_mask.geojson"
REPORT_PATH = config.DATA_PROCESSED / "huc4_area_report.csv"
BOUNDARIES_DIR = config.REPO_ROOT / "data" / "raw" / "boundaries"
AREA_CRS = "EPSG:5070"


class BoundaryNotFoundError(Exception):
    pass


def fetch_huc4(force=False):
    entry = fetch.fetch_and_record(URL, RAW_PATH, params=PARAMS, force=force)
    with open(RAW_PATH, encoding="utf-8") as handle:
        payload = json.load(handle)
    features = payload.get("features", [])
    assert len(features) == 3, f"expected 3 features, got {len(features)}"
    exceeded = payload.get("exceededTransferLimit") or payload.get("properties", {}).get(
        "exceededTransferLimit"
    )
    assert not exceeded, "response reports exceededTransferLimit"
    return entry


def find_california_boundary(root=None):
    root = BOUNDARIES_DIR if root is None else root
    shapefiles = sorted(root.rglob("*.shp"))
    states = [p for p in shapefiles if "state" in p.name.lower()]
    counties = [p for p in shapefiles if "county" in p.name.lower()]
    if len(states) == 1:
        gdf = gpd.read_file(states[0])
        column = "STATEFP" if "STATEFP" in gdf.columns else None
        if column is None:
            raise BoundaryNotFoundError(f"state file {states[0]} has no STATEFP column")
        ca = gdf[gdf[column] == "06"]
        if len(ca) != 1:
            raise BoundaryNotFoundError(f"{states[0]} has {len(ca)} rows with STATEFP 06")
        return ca[["geometry"]].to_crs("EPSG:4326"), f"state outline {states[0].name}"
    if not states and len(counties) == 1:
        gdf = gpd.read_file(counties[0])
        ca = gdf[gdf["STATEFP"] == "06"]
        if ca.empty:
            raise BoundaryNotFoundError(f"{counties[0]} has no rows with STATEFP 06")
        dissolved = ca.dissolve()[["geometry"]]
        return dissolved.to_crs("EPSG:4326"), f"dissolved counties {counties[0].name}"
    listing = [str(p.relative_to(root)) for p in shapefiles]
    raise BoundaryNotFoundError(f"ambiguous or missing California boundary; found: {listing}")


def build_huc_mask_ca():
    huc = gpd.read_file(RAW_PATH).to_crs("EPSG:4326")
    huc = huc[["huc4", "name", "geometry"]].copy()
    ca, source = find_california_boundary()
    clipped = gpd.overlay(huc, ca, how="intersection", keep_geom_type=True)
    clipped = clipped.dissolve(by=["huc4", "name"], as_index=False)
    if len(clipped) != 3 or set(clipped["huc4"]) != set(huc["huc4"]):
        raise AssertionError(f"only {sorted(clipped['huc4'])} survived the clip")
    atomic.write_geojson(clipped.sort_values("huc4").reset_index(drop=True), MASK_PATH)
    full_km2 = huc.set_index("huc4").to_crs(AREA_CRS).area / 1e6
    ca_km2 = clipped.set_index("huc4").to_crs(AREA_CRS).area / 1e6
    report = huc[["huc4", "name"]].copy()
    report["area_km2_full"] = report["huc4"].map(full_km2).round(2)
    report["area_km2_in_ca"] = report["huc4"].map(ca_km2).round(2)
    report["share_in_ca"] = (report["area_km2_in_ca"] / report["area_km2_full"]).round(4)
    report = report.sort_values("huc4").reset_index(drop=True)
    atomic.write_csv(report, REPORT_PATH, index=False)
    return report, source


def run(force=False):
    entry = fetch_huc4(force=force)
    print(f"[wbd] {entry['destination']} {entry['bytes']} bytes skipped={entry['skipped']}")
    print("[wbd] 3 features, no exceededTransferLimit")
    report, source = build_huc_mask_ca()
    print(f"[wbd] California boundary: {source}")
    print(report.to_string(index=False))
    return report
