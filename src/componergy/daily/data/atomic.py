import os
from pathlib import Path


def _tmp_for(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path, path.with_name(path.name + ".tmp")


def write_csv(df, path, **kwargs):
    path, tmp_path = _tmp_for(path)
    df.to_csv(tmp_path, **kwargs)
    os.replace(tmp_path, path)


def write_geojson(gdf, path):
    path, tmp_path = _tmp_for(path)
    gdf.to_file(tmp_path, driver="GeoJSON")
    os.replace(tmp_path, path)


def write_text(text, path):
    path, tmp_path = _tmp_for(path)
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp_path, path)
