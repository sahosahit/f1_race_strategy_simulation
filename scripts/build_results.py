"""
Rebuild every number of record from the committed race data:

    python scripts/build_results.py

Writes params/<race>.json (fitted parameters), results/validation.json
(out-of-sample accuracy), results/strategy_bahrain.json (a worked strategy
comparison), and the results block in README.md. A test checks that the
README block always matches these files.
"""

import itertools
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.calibration import calibrate, clean_laps, driver_pace
from src.config import RACES, RANDOM_SEED
from src.openf1_loader import load_race
from src.params import load_params, params_path, save_params
from src.simulation import predict_lap_time
from src.validation import validate_all

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
README_PATH = os.path.join(REPO_ROOT, "README.md")
BLOCK_START = "<!-- results:start -->"
BLOCK_END = "<!-- results:end -->"
STRATEGY_RACE = "2023_bahrain"
MIN_STINT = 8
BOOTSTRAP_RESAMPLES = 300


def race_name(slug):
    year, _, place = slug.partition("_")
    return f"{place.replace('_', ' ').title()} {year}"


def _rounded(value, digits=4):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: _rounded(item, digits) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item, digits) for item in value]
    return value


def _write_json(name, data):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, name), "w") as handle:
        json.dump(_rounded(data), handle, indent=2)
        handle.write("\n")


def load_all_params():
    return {slug: load_params(slug) for slug in RACES}


def expected_race_time(params, strategy, base_pace):
    """
    Race time without lap noise.

    Noise is drawn the same way for every strategy, so it averages out of a
    comparison; this is the value the Monte Carlo runs scatter around.
    """
    total, race_lap = params.pit_loss * (len(strategy) - 1), 1
    for compound, length in strategy:
        for tyre_age in range(length):
            total += predict_lap_time(params, base_pace, compound, tyre_age, race_lap)
            race_lap += 1
    return total


def max_stint_lengths(laps, params):
    """Longest stint the data can speak for: the oldest clean lap per fitted compound."""
    clean = clean_laps(laps)
    return {
        compound: int(clean.loc[clean["Compound"] == compound, "TyreLife"].max()) + 1
        for compound in params.deg
    }


def best_alternative(params, caps, exclude, min_stint=MIN_STINT):
    """
    Fastest one- or two-stop race that uses two or more compounds and keeps
    every stint within `caps`, so the model is never asked about tyre ages
    it has no data for. Returns None if no such race exists.
    """
    def stint_cost(compound, length):
        # Fuel is left out: it adds the same amount to every strategy.
        return sum(
            predict_lap_time(params, 0.0, compound, age, params.total_laps)
            for age in range(length)
        )

    costs = {
        compound: {length: stint_cost(compound, length)
                   for length in range(min_stint, caps[compound] + 1)}
        for compound in params.deg
    }
    excluded = {tuple(map(tuple, strategy)) for strategy in exclude}
    best, best_cost = None, float("inf")
    for n_stints in (2, 3):
        for compounds in itertools.product(sorted(params.deg), repeat=n_stints):
            if len(set(compounds)) < 2:
                continue
            ranges = [list(costs[c]) for c in compounds[:-1]]
            for lengths in itertools.product(*ranges):
                last = params.total_laps - sum(lengths)
                if last not in costs[compounds[-1]]:
                    continue
                strategy = tuple(zip(compounds, lengths + (last,)))
                cost = params.pit_loss * (n_stints - 1) + sum(
                    costs[c][n] for c, n in strategy
                )
                if cost < best_cost and strategy not in excluded:
                    best, best_cost = strategy, cost
    return list(best) if best else None


def bootstrap_gap(laps, first, second, n_resamples=BOOTSTRAP_RESAMPLES, seed=RANDOM_SEED):
    """
    How sure is the gap between two strategies?

    The race is refitted on drivers drawn at random with replacement, and
    the gap (second minus first, so positive means `first` is faster) is
    recomputed each time. This reflects uncertainty in the fitted wear
    rates and pit loss, which is what actually decides the comparison.
    """
    rng = np.random.default_rng(seed)
    drivers = sorted(laps["Driver"].unique())
    by_driver = {driver: laps[laps["Driver"] == driver] for driver in drivers}
    gaps = []
    for _ in range(n_resamples):
        drawn = rng.choice(drivers, size=len(drivers), replace=True)
        resampled = pd.concat(
            [by_driver[d].assign(Driver=f"{d}#{i}") for i, d in enumerate(drawn)]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                params = calibrate(resampled)
                gaps.append(expected_race_time(params, second, 0.0)
                            - expected_race_time(params, first, 0.0))
            except (ValueError, KeyError):
                continue  # a compound or every pit stop was lost in this draw
    gaps = np.array(gaps)
    return {
        "median": float(np.median(gaps)),
        "p5": float(np.percentile(gaps, 5)),
        "p95": float(np.percentile(gaps, 95)),
        "share_first_faster": float((gaps > 0).mean()),
        "n_resamples": int(len(gaps)),
    }


def label(strategy):
    return " → ".join(f"{compound} ({length})" for compound, length in strategy)


def build_strategy_example(slug=STRATEGY_RACE):
    """Compare the winner's actual stints with the best alternative the model finds."""
    laps = load_race(slug)
    params = load_params(slug)
    finishers = laps.groupby("Driver")["LapTimeSec"].agg(["sum", "count"])
    finishers = finishers[finishers["count"] == params.total_laps]
    winner = finishers["sum"].idxmin()
    own = laps[laps["Driver"] == winner]
    actual = [
        (stint["Compound"].iloc[0], len(stint)) for _, stint in own.groupby("Stint", sort=True)
    ]
    base_pace = driver_pace(params, clean_laps(laps)[lambda t: t["Driver"] == winner])
    caps = max_stint_lengths(laps, params)
    alternative = best_alternative(params, caps, exclude=[actual])

    # Where the real race time differs from the simulated one.
    neutralised = own[own["Neutralised"]]
    neutralised_excess = sum(
        lap.LapTimeSec - predict_lap_time(params, base_pace, lap.Compound, int(lap.TyreLife),
                                          int(lap.LapNumber), bool(lap.FittedNew))
        for lap in neutralised.itertuples()
    )
    strategies = [{"label": label(actual), "kind": "winner's actual stints",
                   "stops": len(actual) - 1,
                   "expected_time": expected_race_time(params, actual, base_pace)}]
    gap = None
    if alternative:
        strategies.append({"label": label(alternative), "kind": "best alternative found",
                           "stops": len(alternative) - 1,
                           "expected_time": expected_race_time(params, alternative, base_pace)})
        gap = bootstrap_gap(laps, actual, alternative)
        gap["point"] = strategies[1]["expected_time"] - strategies[0]["expected_time"]
    return {
        "race": slug,
        "winner": winner,
        "winner_actual_race_time": float(finishers.loc[winner, "sum"]),
        "neutralised_laps": [int(n) for n in neutralised["LapNumber"]],
        "neutralised_excess": float(neutralised_excess),
        "pit_loss": params.pit_loss,
        "max_stint_lengths": caps,
        "strategies": strategies,
        "gap": gap,
    }


def _wear_text(params):
    parts = []
    for compound in sorted(params.deg, key=lambda c: -params.n_laps_fitted[c]):
        deg = params.deg[compound]
        text = f"{compound.title()} {deg.rate:+.3f}"
        if deg.breakpoint is not None:
            text += f", then {deg.rate_after:+.3f} after tyre age {deg.breakpoint}"
        parts.append(f"{text} ({params.n_laps_fitted[compound]} laps)")
    return "; ".join(parts)


def _unfitted_text(params):
    unfitted = {c: n for c, n in params.n_laps_fitted.items() if c not in params.deg}
    return ", ".join(f"{c.title()} ({n} laps)" for c, n in sorted(unfitted.items())) or "—"


def render_results_block(validation, params, strategy):
    """The README results section, built only from the results files."""
    overall = validation["overall"]
    lines = [
        "### Accuracy on drivers the model did not see",
        "",
        "| | Model | Fuel-only baseline | Naive baseline |",
        "|---|---|---|---|",
        f"| Mean absolute error per lap | {overall['model_mae']:.2f} s "
        f"| {overall['fuel_baseline_mae']:.2f} s | {overall['baseline_mae']:.2f} s |",
        f"| Median error on the summed time of the scored laps "
        f"| {overall['model_total_err_pct_median']:.2f}% | — "
        f"| {overall['baseline_total_err_pct_median']:.2f}% |",
        "",
        f"Scored on {overall['n_laps']:,} laps from {overall['n_drivers']} driver-races "
        f"across {overall['n_races']} races.",
        "",
        "| Race | Drivers scored | Drivers skipped | Laps | Model (s/lap) | Fuel-only (s/lap) "
        "| Naive (s/lap) |",
        "|---|---|---|---|---|---|---|",
    ]
    for race in validation["races"]:
        lines.append(
            f"| {race_name(race['race'])} | {race['n_drivers']} | {len(race['skipped_drivers'])} "
            f"| {race['n_laps']} | {race['model_mae']:.2f} | {race['fuel_baseline_mae']:.2f} "
            f"| {race['baseline_mae']:.2f} |"
        )
    worse = [race_name(r["race"]) for r in validation["races"]
             if r["model_mae"] >= r["fuel_baseline_mae"]]
    lines += ["", (
        f"The model did not beat the fuel-only baseline in: {', '.join(worse)}." if worse
        else "The model beat both baselines in every race."
    )]

    lines += [
        "",
        "### Fitted parameters",
        "",
        "Tyre wear is in seconds per lap of tyre age, with the number of clean laps behind each fit.",
        "",
        "| Race | Fuel (s per lap of fuel) | Pit loss (s) | Lap noise (s) | Tyre wear | Not fitted |",
        "|---|---|---|---|---|---|",
    ]
    for slug, fitted in params.items():
        lines.append(
            f"| {race_name(slug)} | {fitted.fuel_effect:.3f} | {fitted.pit_loss:.1f} "
            f"| {fitted.lap_noise_std:.2f} | {_wear_text(fitted)} | {_unfitted_text(fitted)} |"
        )

    caps = ", ".join(
        f"{compound.title()} {length} laps"
        for compound, length in sorted(strategy["max_stint_lengths"].items())
    )
    lines += [
        "",
        f"### Worked example: {race_name(strategy['race'])}",
        "",
        f"Expected race time for the winner ({strategy['winner']}), fitted pit loss "
        f"{strategy['pit_loss']:.1f} s.",
        "",
        "| Strategy | What it is | Stops | Expected race time (s) |",
        "|---|---|---|---|",
    ]
    for row in strategy["strategies"]:
        lines.append(
            f"| {row['label']} | {row['kind']} | {row['stops']} | {row['expected_time']:.1f} |"
        )
    lines.append("")
    gap = strategy["gap"]
    if gap is None:
        lines.append(
            "No alternative one- or two-stop race fits within the tyre ages seen in "
            f"this race ({caps}), so there is nothing to compare against."
        )
    else:
        ahead = "winner's actual stints" if gap["point"] > 0 else "alternative"
        lines += [
            f"The model puts the {ahead} ahead by {abs(gap['point']):.1f} s. Refitting on "
            f"{gap['n_resamples']} random resamples of the drivers gives a 90% range of "
            f"{gap['p5']:+.1f} to {gap['p95']:+.1f} s for that gap (positive means the "
            f"winner's stints are faster), and the winner's stints come out ahead in "
            f"{gap['share_first_faster']:.0%} of them.",
            "",
            "The alternative is the fastest one- or two-stop race using two compounds, with "
            f"each stint capped at the longest seen in the race ({caps}), so the model is "
            "not asked about tyre ages it has no data for.",
        ]
    simulated = strategy["strategies"][0]["expected_time"]
    difference = strategy["winner_actual_race_time"] - simulated
    laps_text = ", ".join(str(n) for n in strategy["neutralised_laps"]) or "none"
    lines += ["", (
        f"The winner's real race time was {strategy['winner_actual_race_time']:.1f} s, "
        f"{difference:.1f} s more than the simulated time. Of that, "
        f"{strategy['neutralised_excess']:.1f} s is laps run under a safety car or virtual "
        f"safety car (laps {laps_text}), which the simulation does not include. Only the "
        "difference between strategies is meaningful, not the absolute time."
    )]
    return "\n".join(lines)


def read_results_block(readme_text):
    start = readme_text.index(BLOCK_START) + len(BLOCK_START)
    return readme_text[start:readme_text.index(BLOCK_END)].strip("\n")


def write_results_block(block):
    with open(README_PATH) as handle:
        text = handle.read()
    start = text.index(BLOCK_START) + len(BLOCK_START)
    end = text.index(BLOCK_END)
    with open(README_PATH, "w") as handle:
        handle.write(f"{text[:start]}\n{block}\n{text[end:]}")


def main():
    for slug in RACES:
        save_params(calibrate(load_race(slug)), params_path(slug))
    _write_json("validation.json", validate_all(RACES))
    _write_json("strategy_bahrain.json", build_strategy_example())

    with open(os.path.join(RESULTS_DIR, "validation.json")) as handle:
        validation = json.load(handle)
    with open(os.path.join(RESULTS_DIR, "strategy_bahrain.json")) as handle:
        strategy = json.load(handle)
    block = render_results_block(validation, load_all_params(), strategy)
    write_results_block(block)
    print(block)


if __name__ == "__main__":
    main()
