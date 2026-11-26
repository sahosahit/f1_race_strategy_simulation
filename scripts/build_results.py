"""
Rebuild every number of record from the committed race data:

    python scripts/build_results.py

Writes params/<race>.json (fitted parameters), results/validation.json
(out-of-sample accuracy), results/strategy_bahrain.json (a worked strategy
comparison), and the results block in README.md. A test checks that the
README block always matches these files.
"""

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.calibration import calibrate, clean_laps, driver_pace
from src.config import MONTE_CARLO_RUNS, RACES
from src.openf1_loader import load_race
from src.params import load_params, params_path, save_params
from src.simulation import monte_carlo_comparison, predict_lap_time
from src.validation import validate_all

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
README_PATH = os.path.join(REPO_ROOT, "README.md")
BLOCK_START = "<!-- results:start -->"
BLOCK_END = "<!-- results:end -->"
STRATEGY_RACE = "2023_bahrain"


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
    """Race time without noise: the average the Monte Carlo runs scatter around."""
    total, race_lap = params.pit_loss * (len(strategy) - 1), 1
    for compound, length in strategy:
        for tyre_age in range(length):
            total += predict_lap_time(params, base_pace, compound, tyre_age, race_lap)
            race_lap += 1
    return total


def best_one_stop(params, base_pace, min_stint=10):
    """Fastest one-stop over both orders of the two best-supported compounds."""
    first, second = sorted(params.deg, key=lambda c: -params.n_laps_fitted[c])[:2]
    options = [
        [(a, pit_lap), (b, params.total_laps - pit_lap)]
        for a, b in ((first, second), (second, first))
        for pit_lap in range(min_stint, params.total_laps - min_stint + 1)
    ]
    return min(options, key=lambda s: expected_race_time(params, s, base_pace))


def build_strategy_example(slug=STRATEGY_RACE):
    """Compare the winner's actual stints with the best one-stop the model finds."""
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
    one_stop = best_one_stop(params, base_pace)

    def label(strategy):
        return " → ".join(f"{compound} ({length})" for compound, length in strategy)

    strategies = {label(actual): actual, label(one_stop): one_stop}
    results = monte_carlo_comparison(params, strategies, base_pace, n_runs=MONTE_CARLO_RUNS)
    return {
        "race": slug,
        "winner": winner,
        "winner_actual_race_time": float(finishers.loc[winner, "sum"]),
        "base_pace": base_pace,
        "pit_loss": params.pit_loss,
        "n_runs": MONTE_CARLO_RUNS,
        "strategies": [
            {
                "label": name,
                "kind": kind,
                "stops": len(strategies[name]) - 1,
                "mean": results[name]["mean"],
                "p5": results[name]["p5"],
                "p95": results[name]["p95"],
            }
            for name, kind in zip(strategies, ("winner's actual stints", "best one-stop found"))
        ],
    }


def _wear_text(params):
    parts = []
    for compound in sorted(params.deg, key=lambda c: -params.n_laps_fitted[c]):
        deg = params.deg[compound]
        text = f"{compound.title()} {deg.rate:+.3f}"
        if deg.breakpoint is not None:
            text += f", then {deg.rate_after:+.3f} after lap {deg.breakpoint}"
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
        "| | Model | Naive baseline |",
        "|---|---|---|",
        f"| Mean error per lap | {overall['model_mae']:.2f} s | {overall['baseline_mae']:.2f} s |",
        f"| Median error on total predicted time | {overall['model_total_err_pct_median']:.2f}% "
        f"| {overall['baseline_total_err_pct_median']:.2f}% |",
        "",
        f"Scored on {overall['n_laps']:,} laps from {overall['n_drivers']} driver-races "
        f"across {overall['n_races']} races.",
        "",
        "| Race | Drivers scored | Drivers skipped | Laps | Model (s/lap) | Baseline (s/lap) |",
        "|---|---|---|---|---|---|",
    ]
    for race in validation["races"]:
        lines.append(
            f"| {race_name(race['race'])} | {race['n_drivers']} | {len(race['skipped_drivers'])} "
            f"| {race['n_laps']} | {race['model_mae']:.2f} | {race['baseline_mae']:.2f} |"
        )
    worse = [race_name(r["race"]) for r in validation["races"]
             if r["model_mae"] >= r["baseline_mae"]]
    lines += ["", (
        f"The model did not beat the baseline in: {', '.join(worse)}." if worse
        else "The model beat the baseline in every race."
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

    first, second = sorted(strategy["strategies"], key=lambda s: s["mean"])
    lines += [
        "",
        f"### Worked example: {race_name(strategy['race'])}",
        "",
        f"Simulated for the winner ({strategy['winner']}), {strategy['n_runs']:,} runs each, "
        f"fitted pit loss {strategy['pit_loss']:.1f} s.",
        "",
        "| Strategy | What it is | Mean race time (s) | 5%–95% range (s) |",
        "|---|---|---|---|",
    ]
    for row in strategy["strategies"]:
        lines.append(
            f"| {row['label']} | {row['kind']} | {row['mean']:.1f} "
            f"| {row['p5']:.1f}–{row['p95']:.1f} |"
        )
    lines += ["", (
        f"The model puts the {first['kind']} ahead by {second['mean'] - first['mean']:.1f} s. "
        f"The winner's real race time was {strategy['winner_actual_race_time']:.1f} s; the "
        "simulation leaves out the standing start and traffic, so only the difference "
        "between strategies is meaningful, not the absolute time."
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
