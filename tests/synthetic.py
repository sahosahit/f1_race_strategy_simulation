"""
Synthetic races generated from a known set of parameters.

If calibration is given laps produced by the model itself, it should hand
back the parameters that produced them. These helpers build such races.
"""

import numpy as np
import pandas as pd

from src.openf1_loader import TIDY_COLUMNS
from src.params import CompoundDeg, RaceParams
from src.simulation import predict_lap_time

TRUTH = RaceParams(
    race="synthetic",
    total_laps=57,
    fuel_effect=0.04,
    compound_offset={"HARD": 0.0, "MEDIUM": -0.4, "SOFT": -0.8},
    deg={
        "HARD": CompoundDeg(rate=0.05, breakpoint=20, rate_after=0.15),
        "MEDIUM": CompoundDeg(rate=0.08, breakpoint=None, rate_after=None),
        "SOFT": CompoundDeg(rate=0.12, breakpoint=None, rate_after=None),
    },
    new_tyre_effect=-0.3,
    pit_loss=22.0,
    lap_noise_std=0.3,
    n_laps_fitted={},
)


def default_strategies(total_laps=57, n_drivers=20):
    """Staggered one- and two-stop races so fuel and tyre age are not tied together."""
    strategies = []
    for i in range(n_drivers):
        if i % 2 == 0:
            first = 12 + i // 2
            strategies.append([("MEDIUM", first), ("HARD", total_laps - first)])
        else:
            first, second = 10 + i // 2, 18 + (i % 5)
            strategies.append(
                [("MEDIUM", first), ("HARD", second), ("MEDIUM", total_laps - first - second)]
            )
    return strategies


def driver_name(index):
    return f"D{index:02d}"


def make_race(truth=TRUTH, strategies=None, seed=0, race="synthetic"):
    """Tidy lap table for a race where every lap follows `truth` plus noise."""
    rng = np.random.default_rng(seed)
    strategies = strategies or default_strategies(truth.total_laps)
    rows = []
    for index, strategy in enumerate(strategies):
        base_pace = 90.0 + 0.1 * index
        race_lap = 1
        for stint_number, (compound, length) in enumerate(strategy, start=1):
            for tyre_age in range(length):
                pit_in = tyre_age == length - 1 and stint_number < len(strategy)
                pit_out = tyre_age == 0 and stint_number > 1
                lap_time = predict_lap_time(truth, base_pace, compound, tyre_age, race_lap)
                lap_time += rng.normal(0.0, truth.lap_noise_std)
                lap_time += 0.4 * truth.pit_loss * pit_in + 0.6 * truth.pit_loss * pit_out
                rows.append({
                    "Race": race, "Driver": driver_name(index), "LapNumber": race_lap,
                    "LapTimeSec": lap_time, "Stint": stint_number, "Compound": compound,
                    "TyreLife": tyre_age, "FittedNew": True, "IsPitInLap": pit_in,
                    "IsPitOutLap": pit_out, "Neutralised": False,
                    "TotalLaps": truth.total_laps,
                })
                race_lap += 1
    return pd.DataFrame(rows, columns=TIDY_COLUMNS)
