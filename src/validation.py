"""
Out-of-sample check of the lap-time model.

For each driver in a race:
  1. fit the model on every other driver (the driver's laps are never seen);
  2. estimate the driver's pace from their first stint only;
  3. predict their clean laps in every later stint.

Two baselines put the result in context:
  - naive: every later lap equals the driver's first-stint average;
  - fuel-only: the first-stint average corrected for fuel burn, with no tyre
    model at all. This is the one that matters: beating it shows the tyre
    part of the model is adding something.
"""

import numpy as np

from .calibration import calibrate, clean_laps, driver_pace
from .openf1_loader import load_race
from .simulation import predict_lap_time

MIN_FIRST_STINT_LAPS = 8
MIN_LATER_LAPS = 10


def _score_driver(laps, clean, driver):
    """Score one held-out driver, or return None if there is too little to score."""
    own = clean[clean["Driver"] == driver]
    first_stint = laps.loc[laps["Driver"] == driver, "Stint"].min()
    first, later = own[own["Stint"] == first_stint], own[own["Stint"] > first_stint]
    if len(first) < MIN_FIRST_STINT_LAPS or len(later) < MIN_LATER_LAPS:
        return None

    params = calibrate(laps, exclude_drivers=[driver])
    first = first[first["Compound"].isin(list(params.deg))]
    later = later[later["Compound"].isin(list(params.deg))]
    if len(first) < MIN_FIRST_STINT_LAPS or len(later) < MIN_LATER_LAPS:
        return None

    pace = driver_pace(params, first)
    actual = later["LapTimeSec"].to_numpy()
    predicted = np.array([
        predict_lap_time(params, pace, lap.Compound, int(lap.TyreLife),
                         int(lap.LapNumber), bool(lap.FittedNew))
        for lap in later.itertuples()
    ])
    baseline = np.full(len(actual), first["LapTimeSec"].mean())
    # Fuel-only baseline: no tyre model at all, just the car getting lighter.
    remaining = lambda laps: (laps["TotalLaps"] - laps["LapNumber"]).to_numpy()
    fuel_free = (first["LapTimeSec"].to_numpy() - params.fuel_effect * remaining(first)).mean()
    fuel_baseline = fuel_free + params.fuel_effect * remaining(later)
    return {
        "driver": driver,
        "n_laps": int(len(actual)),
        "model_mae": float(np.abs(actual - predicted).mean()),
        "baseline_mae": float(np.abs(actual - baseline).mean()),
        "fuel_baseline_mae": float(np.abs(actual - fuel_baseline).mean()),
        "mean_error": float((actual - predicted).mean()),
        "model_total_err_pct": float(abs(actual.sum() - predicted.sum()) / actual.sum() * 100),
        "baseline_total_err_pct": float(abs(actual.sum() - baseline.sum()) / actual.sum() * 100),
    }


def _lap_weighted(scores, key):
    laps = sum(s["n_laps"] for s in scores)
    return sum(s[key] * s["n_laps"] for s in scores) / laps


def _summary(scores):
    return {
        "n_drivers": len(scores),
        "n_laps": sum(s["n_laps"] for s in scores),
        "model_mae": _lap_weighted(scores, "model_mae"),
        "baseline_mae": _lap_weighted(scores, "baseline_mae"),
        "fuel_baseline_mae": _lap_weighted(scores, "fuel_baseline_mae"),
        "model_total_err_pct_median": float(np.median([s["model_total_err_pct"] for s in scores])),
        "baseline_total_err_pct_median": float(
            np.median([s["baseline_total_err_pct"] for s in scores])
        ),
    }


def validate_race(laps):
    """Leave-one-driver-out validation for one race's tidy lap table."""
    clean = clean_laps(laps)
    scores, skipped = [], []
    for driver in sorted(laps["Driver"].unique()):
        score = _score_driver(laps, clean, driver)
        if score is None:
            skipped.append(driver)
        else:
            scores.append(score)
    if not scores:
        raise ValueError("No driver had enough laps to validate on.")
    return {
        "race": str(laps["Race"].iloc[0]),
        **_summary(scores),
        "skipped_drivers": skipped,
        "per_driver": scores,
    }


def validate_all(slugs):
    """Validate every race and pool the results, weighting by laps scored."""
    races = [validate_race(load_race(slug)) for slug in slugs]
    every_driver = [score for race in races for score in race["per_driver"]]
    return {
        "overall": {"n_races": len(races), **_summary(every_driver)},
        "races": races,
    }
