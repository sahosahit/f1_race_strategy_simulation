"""
Fit the lap-time model to one race.

All drivers are fitted together by least squares on clean laps:

    lap = driver pace
        + compound offset
        + fuel effect x laps remaining
        + wear rate (per compound) x tyre age
        + new-tyre effect on the first laps of a new set

Fitting the whole field at once is what separates fuel from tyre wear.
Within one stint both change by one lap per lap and cannot be told apart,
but drivers pit on different laps, so at any point in the race the field
carries the same fuel on tyres of different ages.
"""

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import (
    HINGE_BREAKPOINTS, HINGE_MIN_BIC_GAIN, MIN_COMPOUND_LAPS, NEW_TYRE_LAPS,
    OUTLIER_FACTOR,
)
from .params import CompoundDeg, RaceParams
from .simulation import predict_lap_time

MIN_LAPS_BEYOND_HINGE = 15


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Laps that show the car's real pace.

    Drops pit in-laps and out-laps, the standing-start lap, laps under a
    safety car, and any lap slower than 107% of that driver's median (spins,
    damage, heavy traffic).
    """
    keep = ~(laps["IsPitInLap"] | laps["IsPitOutLap"] | laps["Neutralised"]
             | (laps["LapNumber"] == 1))
    kept = laps[keep]
    median = kept.groupby("Driver")["LapTimeSec"].transform("median")
    return kept[kept["LapTimeSec"] <= OUTLIER_FACTOR * median]


def _design_matrix(laps, drivers, compounds, reference, hinges):
    """Columns of the regression, in the order _unpack reads them back."""
    age = laps["TyreLife"].to_numpy(dtype=float)
    compound = laps["Compound"].to_numpy()
    columns = [(laps["Driver"].to_numpy() == d).astype(float) for d in drivers]
    columns += [(compound == c).astype(float) for c in compounds if c != reference]
    columns.append((laps["TotalLaps"] - laps["LapNumber"]).to_numpy(dtype=float))
    columns += [np.where(compound == c, age, 0.0) for c in compounds]
    new_tyre = laps["FittedNew"].to_numpy(dtype=bool) & (age < NEW_TYRE_LAPS)
    columns.append(new_tyre.astype(float))
    columns += [
        np.where(compound == c, np.clip(age - breakpoint, 0.0, None), 0.0)
        for c, breakpoint in hinges.items()
    ]
    return np.column_stack(columns)


def _fit(laps, drivers, compounds, reference, hinges):
    """Least-squares fit. Returns (coefficients, sum of squared errors, rank)."""
    matrix = _design_matrix(laps, drivers, compounds, reference, hinges)
    target = laps["LapTimeSec"].to_numpy(dtype=float)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    residuals = target - matrix @ coefficients
    return coefficients, float(residuals @ residuals), int(rank)


def _select_hinges(laps, drivers, compounds, reference):
    """
    Decide, compound by compound, whether wear speeds up after some tyre age.

    A hinge is kept only if it steepens wear and improves BIC by at least
    HINGE_MIN_BIC_GAIN. It costs two parameters (the extra slope and the
    breakpoint that was searched for), so a hinge has to earn its place.
    """
    n = len(laps)
    hinges = {}
    for compound in compounds:  # already ordered by lap count
        ages = laps.loc[laps["Compound"] == compound, "TyreLife"]
        candidates = [
            b for b in HINGE_BREAKPOINTS if (ages > b).sum() >= MIN_LAPS_BEYOND_HINGE
        ]
        if not candidates:
            continue
        _, sse_linear, _ = _fit(laps, drivers, compounds, reference, hinges)
        best = None
        for breakpoint in candidates:
            trial = {**hinges, compound: breakpoint}
            coefficients, sse, _ = _fit(laps, drivers, compounds, reference, trial)
            extra_slope = coefficients[-1]  # the trial hinge is the last column
            if extra_slope > 0 and (best is None or sse < best[1]):
                best = (breakpoint, sse)
        if best is None:
            continue
        bic_gain = n * np.log(sse_linear / best[1]) - 2 * np.log(n)
        if bic_gain >= HINGE_MIN_BIC_GAIN:
            hinges[compound] = best[0]
    return hinges


def _pit_loss(laps, params, paces):
    """
    Time lost by stopping: how much longer the in-lap and out-lap took than
    the model expects for two ordinary laps at those tyre ages. Median over
    green-flag stops.
    """
    rows = laps.set_index(["Driver", "LapNumber"])
    losses = []
    for (driver, lap_number), out_lap in rows[rows["IsPitOutLap"]].iterrows():
        key = (driver, lap_number - 1)
        if driver not in paces or key not in rows.index:
            continue
        in_lap = rows.loc[key]
        pair = (in_lap, out_lap)
        if any(lap["Neutralised"] or lap["Compound"] not in params.deg for lap in pair):
            continue
        expected = sum(
            predict_lap_time(params, paces[driver], lap["Compound"], int(lap["TyreLife"]),
                             number, bool(lap["FittedNew"]))
            for lap, number in zip(pair, (lap_number - 1, lap_number))
        )
        losses.append(in_lap["LapTimeSec"] + out_lap["LapTimeSec"] - expected)
    if not losses:
        raise ValueError("No green-flag pit stops to estimate pit loss from.")
    return float(np.median(losses))


def calibrate(laps: pd.DataFrame, exclude_drivers=()) -> RaceParams:
    """
    Fit a RaceParams from one race's tidy lap table.

    Args:
        laps: tidy lap table (see src.openf1_loader)
        exclude_drivers: drivers left out of the fit, for validation
    """
    laps = laps[~laps["Driver"].isin(list(exclude_drivers))]
    clean = clean_laps(laps)

    counts = clean["Compound"].value_counts()
    compounds = [c for c in counts.index if counts[c] >= MIN_COMPOUND_LAPS]
    if not compounds:
        raise ValueError("No compound has enough clean laps to fit.")
    reference = compounds[0]  # most clean laps
    clean = clean[clean["Compound"].isin(compounds)]
    drivers = sorted(clean["Driver"].unique())

    hinges = _select_hinges(clean, drivers, compounds, reference)
    coefficients, sse, rank = _fit(clean, drivers, compounds, reference, hinges)

    # Read the coefficients back in the order _design_matrix laid them out.
    position = iter(coefficients)
    paces = {driver: float(next(position)) for driver in drivers}
    offsets = {reference: 0.0}
    offsets.update({c: float(next(position)) for c in compounds if c != reference})
    fuel_effect = float(next(position))
    rates = {c: float(next(position)) for c in compounds}
    new_tyre_effect = float(next(position))
    extra_slopes = {c: float(next(position)) for c in hinges}

    if fuel_effect < 0:
        warnings.warn(
            f"Fitted fuel effect is negative ({fuel_effect:.4f} s/lap); using 0. "
            "A lighter car cannot be slower, so the data could not separate "
            "fuel from tyre wear and track evolution here.",
            RuntimeWarning,
        )
        fuel_effect = 0.0

    deg = {
        c: CompoundDeg(
            rate=rates[c],
            breakpoint=hinges.get(c),
            rate_after=rates[c] + extra_slopes[c] if c in hinges else None,
        )
        for c in compounds
    }
    params = RaceParams(
        race=str(laps["Race"].iloc[0]),
        total_laps=int(laps["TotalLaps"].iloc[0]),
        fuel_effect=fuel_effect,
        compound_offset=offsets,
        deg=deg,
        new_tyre_effect=new_tyre_effect,
        pit_loss=0.0,
        lap_noise_std=float(np.sqrt(sse / (len(clean) - rank))),
        n_laps_fitted={c: int(n) for c, n in counts.items()},
    )
    return replace(params, pit_loss=_pit_loss(laps, params, paces))


def driver_pace(params: RaceParams, driver_laps: pd.DataFrame) -> float:
    """
    A driver's base pace: the average gap between their lap times and what
    the model predicts for a driver with base pace 0 on the same laps.
    Laps on compounds without a fit are ignored.
    """
    usable = driver_laps[driver_laps["Compound"].isin(list(params.deg))]
    gaps = [
        lap.LapTimeSec - predict_lap_time(
            params, 0.0, lap.Compound, int(lap.TyreLife), int(lap.LapNumber),
            bool(lap.FittedNew),
        )
        for lap in usable.itertuples()
    ]
    return float(np.mean(gaps))
