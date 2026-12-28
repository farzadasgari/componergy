<div align="center">

# Componergy

### Gas still meets California’s evening heat as batteries transform the grid

[![GitHub stars](https://img.shields.io/github/stars/farzadasgari/componergy?style=flat-square)](https://github.com/farzadasgari/componergy/stargazers)
[![GitHub issues](https://img.shields.io/github/issues/farzadasgari/componergy?style=flat-square)](https://github.com/farzadasgari/componergy/issues)
[![GitHub license](https://img.shields.io/github/license/farzadasgari/componergy?style=flat-square)](https://github.com/farzadasgari/componergy/blob/main/LICENSE)

</div>

Componergy is the code behind a study of what powers California on hot summer evenings. It combines hourly electricity
supply for the summers of 2018 to 2026 with population-weighted temperature and dryness, and estimates how much gas,
imports and batteries give when a day turns hot.

> **Manuscript status:** in preparation.

## Main results

- A hot day (33.9 °C, the 95th percentile of summer) raises the evening need for flexible supply by 5.6 GW (95% confidence interval 5.3 to 5.9).
- Gas covers all of this increase. The average evening output of batteries changes by 0.03 GW (−0.17 to 0.23).
- Batteries supply about as much as gas on a typical evening in 2026, up from almost nothing in 2018.
- Heat and drought add up. The data exclude an extra effect above 0.6 GW.

## Repository layout

| Path | Content |
|---|---|
| `src/componergy/daily/` | daily and hourly analysis: data, indices, models, figures |
| `scripts/daily/` | one runner for each step |
| `tests/` | tests (`tests/daily/` for the daily analysis) |
| `docs/daily/` | figure captions, download list, log of analysis decisions, predictions for summer 2026 |
| `src/componergy/` (other folders) | monthly climate indices, generation and demand, used in the supplement |

## Installation

Python 3.11 or later.

```bash
git clone https://github.com/farzadasgari/componergy.git
cd componergy
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

`requirements-lock.txt` lists the exact package versions used for the paper.

## Reproduce the paper

1. Download the data package from https://doi.org/10.5281/zenodo.25662124 and unpack it in the repository folder.
2. Run the steps below.

```bash
python -m scripts.daily.run_reproduce
```

The figures are written to `outputs/daily/figures/final/`, their source data to `outputs/daily/source_data/` and the
tables to `outputs/daily/tables/`.

To start from the original sources instead, see `docs/daily/download_manifest.json` for the address, size and checksum
of every file downloaded for the daily analysis.

## Data sources

| Data | Source |
|---|---|
| Demand and supply by source | California Independent System Operator, Today’s Outlook |
| Hourly wind, plant capacity, monthly generation, gas price | US Energy Information Administration (Forms EIA-930, EIA-860 and EIA-923; Henry Hub) |
| Daily temperature and precipitation | NOAA nClimGrid-Daily |
| Population | US Census Bureau, 2020 Census |
| Hourly supply, 2010–2017 (sensitivity test) | daily reports of the California Independent System Operator, from the Internet Archive and a public copy |
| Monthly electricity use by county and sector | California Energy Commission, https://doi.org/10.5281/zenodo.23599635 |
| Outlines of the climate regions | Western Regional Climate Center, from Cal-Adapt (https://cal-adapt.org) |

## Tests

```bash
python -m pytest
```

Tests that need the data are skipped when the data package is absent.

## Citation

Please cite the archived release. `CITATION.cff` holds the details.

## License

The code is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

## Contact

For any inquiries, please contact:

- khufarzadasgari@gmail.com
- std_farzad.asgari@khu.ac.ir

## Links

### Farzad Asgari

<div align="center">

[![github](https://img.shields.io/badge/GitHub-6e5494?style=for-the-badge&logo=github&logoColor=white)](https://github.com/farzadasgari)
[![Google Scholar Badge](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=fff&style=for-the-badge)](https://scholar.google.com/citations?user=Rhue_kkAAAAJ&hl=en)
[![linkedin](https://custom-icon-badges.demolab.com/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin-white&logoColor=white)](https://www.linkedin.com/in/farzad-asgari)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0008--3800--0408-A6CE39?logo=orcid&logoColor=fff&style=for-the-badge)](https://orcid.org/0009-0008-3800-0408)

</div>

### Seyed Hossein Mohajeri

<div align="center">

[![Google Scholar Badge](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=fff&style=for-the-badge)](https://scholar.google.com/citations?user=E8PFUBEAAAAJ&hl=en)
[![linkedin](https://custom-icon-badges.demolab.com/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin-white&logoColor=white)](https://www.linkedin.com/in/hossein-mohajeri)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8056--293X-A6CE39?logo=orcid&logoColor=fff&style=for-the-badge)](https://orcid.org/0000-0002-8056-293X)

</div>

### Mohammad Reza Nikoo

<div align="center">

[![Google Scholar Badge](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=fff&style=for-the-badge)](https://scholar.google.com/citations?hl=en&user=tbsw9yAAAAAJ)
[![linkedin](https://custom-icon-badges.demolab.com/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin-white&logoColor=white)](https://www.linkedin.com/in/mohammad-reza-nikoo-2a819b55)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3740--4389-A6CE39?logo=orcid&logoColor=fff&style=for-the-badge)](https://orcid.org/0000-0002-3740-4389)

</div>

### Jiří Šimůnek

<div align="center">

[![Google Scholar Badge](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=fff&style=for-the-badge)](https://scholar.google.com/citations?hl=en&user=ONLhP1gAAAAJ)
[![linkedin](https://custom-icon-badges.demolab.com/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin-white&logoColor=white)](https://www.linkedin.com/in/jiri-simunek-69435025)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--0166--6563-A6CE39?logo=orcid&logoColor=fff&style=for-the-badge)](https://orcid.org/0000-0002-0166-6563)

</div>

