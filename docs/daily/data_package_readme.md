# Data for "Gas still meets California's evening heat as batteries transform the grid"

This package holds the processed data, the result tables and the source data of every figure. Unpack it in the folder of
the code repository (https://github.com/farzadasgari/componergy, version 2.0.0). The paths inside match the repository.

## Conventions
- Hours are local (America/Los_Angeles) and mark the start of the hour. The exception is the hourly files in
  `data/daily/processed/`: their `utc_time` and `local_time` columns mark the end of the hour. The evening is 17:00 to
  22:00.
- An empty cell is a missing value. It is never zero.
- Units are in the column names.

## Files
The nine tables whose names start with `s1h_`, `s3a_` and `s3b_` are copies of earlier results. `run_reproduce` does not
rebuild them, because the simulation needs a long run; the two `s1h_` tables come from the design step before it.

{{FILE_TABLE}}

## Sources
Values were computed from public data of the California Independent System Operator, the US Energy Information
Administration, NOAA (nClimGrid-Daily), the US Census Bureau and the California Energy Commission. Demand and supply by
source: California ISO, Today's Outlook (https://www.caiso.com/todays-outlook), averaged to hours and days by the
authors. The Henry Hub gas price is published by the US Energy Information Administration, which names Refinitiv, an LSEG
business, as its source. The outlines of the 11 climate regions are those of the Western Regional Climate Center, taken
from Cal-Adapt (https://cal-adapt.org). The original files are not included. For the daily analysis, their addresses and checksums are in
`docs/daily/download_manifest.json` of the code repository. County electricity use is available at
https://doi.org/10.5281/zenodo.23599635.

## Licence
Creative Commons Attribution 4.0 International (CC BY 4.0) for the work of the authors. The California ISO data, the
Henry Hub gas price and the outlines of California and its climate regions remain under the terms of their sources;
please credit the California ISO when you use its data.
