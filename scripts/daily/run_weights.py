import argparse


from componergy.daily.data import weights

TOLERANCE = 1e-12
FIRST_RUN = "FIRST RUN"


def acceptance(results):
    maps = results["maps"]
    land = results["land"]
    inside = results["inside"]
    supports = {"W_H": land, "RW1": land, "RW2": land, "RW3": land, "W_D": land & inside}
    sums = {name: float(w.sum()) for name, w in maps.items()}
    sums_ok = all(abs(total - 1.0) <= TOLERANCE for total in sums.values()) and all(bool((w >= 0).all()) for w in maps.values())
    supports_ok = all(not bool((maps[name][~supports[name]] > 0).any()) for name in maps)
    summary = results["summary"]
    assigned = int(round(results["h_stats"]["total_population_assigned"]))
    info = results["info"]
    return [
        ("2 sums to 1 within 1e-12, nonnegative, supports correct", sums_ok and supports_ok, sums),
        (
            "3 block groups, zero-population rows, assigned population",
            summary["rows"] == weights.CA_BLOCK_GROUPS
            and summary["zero_population_rows"] == weights.CA_ZERO_POPULATION
            and assigned == weights.CA_POPULATION,
            f"{summary['rows']} / {summary['zero_population_rows']} / {assigned}",
        ),
        (
            "4 land mask identical across probe months, no NaN on land in the baseline months",
            not results["differing"] and info["n_months"] == 900,
            f"{results['probe_counts']}; {info['n_months']} months, {info['n_days']} days",
        ),
        (
            "5 guards: area ratio, precipitation range, W_D polygon area ratio",
            all(results["guards"].values()),
            f"land/state {results['ratio']:.4f}; {results['state_precip']:.1f} mm/yr; W_D {results['wd_ratio']:.4f}",
        ),
        (
            "6 county match is 58, nearest-county cells at most 1 percent",
            results["n_counties"] == 58 and results["n_nearest"] / results["n_land"] <= 0.01,
            f"{results['n_counties']} counties; {results['n_nearest']} of {results['n_land']} cells; fallback counties {results['n_fallback']}",
        ),
        (
            "7 climatology cache reused and weight arrays identical to the previous run",
            FIRST_RUN
            if results["identical_to_previous"] is None
            else bool(info["reused"]) and results["identical_to_previous"] is True,
            f"reused={info['reused']} identical={results['identical_to_previous']}",
        ),
    ]


def status_of(ok):
    if ok == FIRST_RUN:
        return FIRST_RUN
    return "PASS" if ok else "FAIL"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the S1d weight maps")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    results = weights.run(force=args.force)
    print(f"[weights] land cells: {results['n_land']}; precipitation units: {results['info']['units']}")
    print(results["sanity"].to_string(index=False))
    for label, ok, detail in acceptance(results):
        print(f"[acceptance] {status_of(ok)} {label}: {detail}")


if __name__ == "__main__":
    main()
