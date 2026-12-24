import json

import pandas as pd

from componergy.daily import config
from componergy.daily.data import atomic, caiso_early


def link_shares(archive, github):
    rows = []
    for name in caiso_early.LINK_COLUMNS:
        share, hours = caiso_early.share_within(archive[name], github[name], 0)
        rows.append({"column": name, "common_hours": hours, "share_within_1_mw": share})
    return pd.DataFrame(rows)


def run():
    config.ensure_dirs()
    days = caiso_early.season_days(config.S3A_LINK_YEARS[0], config.S3A_LINK_YEARS[-1])
    archive = caiso_early.load_archive(days)[0]
    table = link_shares(archive, caiso_early.load_github()[0])
    atomic.write_csv(table, config.S3A_X2_PATH, index=False)
    atomic.write_text(json.dumps(json.loads(table.to_json(orient="records")), indent=1) + "\n", config.S3A_X2_LOG)
    return table


def main():
    print(run().to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
