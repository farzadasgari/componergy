# Forking paths ledger (daily analysis)

Every look at outcomes is logged here with its tier: T0 means no outcomes were seen; T1 means outcomes were seen but blind to the target contrast; T2 means outcomes were seen in a way that is prohibited before the freeze.

| Date | Tier | What was looked at | Outcome data touched | Decision informed |
|---|---|---|---|---|
| 2026.11.29 | T0 | Novelty literature search; three web snippets about summer-2026 grid topics appeared incidentally (Axios 19 Aug 2026; a GitHub pull request using 2019-2026 EIA-930 data; an Oct 2026 blog). None was opened and nothing from them is used. | None (no CAISO 2026 numbers seen) | None |
| 2026.11.29 | T0 | During Claude's data-source search an EIA Today in Energy snippet stated record-low California gas spot prices for Jan-May 2026 and a falling gas share in California's generation mix. Not opened; nothing from it is used. | None (no CAISO numbers seen) | None |
| 2026.11.29 | T0 | Source audit S1a: local climate files inspected; EIA-930 file index (file names only) read; no EIA-930 data file requested | None | Source choices: USGS WBD for HUC4, Henry Hub gas price, EIA-860 2025, BALANCE files first for EIA-930 |
| 2026.11.29 | T0 | Climate data audit (completeness, staleness vs NOAA server, 2026-09 file added); climate data only | None (climate only; no grid outcome data) | Which climate files must be re-downloaded before the freeze |
| 2026.12.02 | T1 | S1d weight maps: annual county electricity consumption totals from the CEC workbook (2015-2024) used only as fixed RW3 weights; all other S1d inputs (Census 2020 block-group centroids, HUC4 mask, state and county outlines, precipitation 1951-2025) are T0 | County annual consumption totals only; no climate or dryness link examined | RW3 weights (RB only) |
