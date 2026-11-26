"""
Lap-time model and Monte Carlo race simulation for one car.

A lap time is built from fitted parameters (see src.params.RaceParams):

    lap = base pace
        + compound offset
        + fuel effect x laps of fuel still on board
        + tyre wear for the compound at its current age
        + new-tyre effect on the first laps of a new set (in practice the first
          flying lap: the lap before it is an out-lap, whose cost is in pit loss)
        + random lap-to-lap noise

Base pace is the driver's lap time on the reference compound with an empty
tank and no tyre wear. The car is heaviest at the start, so the fuel term is
largest on lap 1 and zero on the last lap.

Limits: one car alone on the track. No traffic, overtaking or safety cars.
"""

import numpy as np

from .config import MONTE_CARLO_RUNS, NEW_TYRE_LAPS, RANDOM_SEED
from .params import RaceParams


def tyre_wear(params: RaceParams, compound: str, tyre_age: int) -> float:
    """Seconds lost to tyre wear on a tyre that has done `tyre_age` laps."""
    if compound not in params.deg:
        available = ", ".join(sorted(params.deg))
        raise ValueError(
            f"No fitted parameters for {compound} at {params.race}. "
            f"Available compounds: {available}."
        )
    deg = params.deg[compound]
    if deg.breakpoint is None or tyre_age <= deg.breakpoint:
        return deg.rate * tyre_age
    return deg.rate * deg.breakpoint + deg.rate_after * (tyre_age - deg.breakpoint)


def predict_lap_time(params: RaceParams, base_pace: float, compound: str,
                     tyre_age: int, race_lap: int, fitted_new: bool = True) -> float:
    """
    Expected lap time, without noise.

    Args:
        base_pace: lap time on the reference compound, empty tank, no wear
        tyre_age: laps already done on this set (0 on its first lap)
        race_lap: lap of the race, starting at 1
        fitted_new: whether this set was new when fitted
    """
    wear = tyre_wear(params, compound, tyre_age)  # rejects compounds with no fit
    lap_time = base_pace + params.compound_offset[compound] + wear
    lap_time += params.fuel_effect * (params.total_laps - race_lap)
    if fitted_new and tyre_age < NEW_TYRE_LAPS:
        lap_time += params.new_tyre_effect
    return lap_time


def simulate_race(params: RaceParams, strategy, base_pace: float,
                  rng: np.random.Generator) -> float:
    """
    Total race time for one strategy, with random lap-to-lap noise.

    Args:
        strategy: list of (compound, stint_length), e.g. [("SOFT", 20), ("HARD", 37)]
    """
    if not strategy or any(length < 1 for _, length in strategy):
        raise ValueError("A strategy needs one or more stints of at least 1 lap each.")
    stint_laps = sum(length for _, length in strategy)
    if stint_laps != params.total_laps:
        raise ValueError(
            f"Strategy covers {stint_laps} laps but the race is {params.total_laps} laps."
        )

    total = params.pit_loss * (len(strategy) - 1)
    race_lap = 1
    for compound, length in strategy:
        for tyre_age in range(length):
            total += predict_lap_time(params, base_pace, compound, tyre_age, race_lap)
            race_lap += 1
    total += rng.normal(0.0, params.lap_noise_std, size=params.total_laps).sum()
    return float(total)


def monte_carlo_comparison(params: RaceParams, strategies, base_pace: float,
                           n_runs: int = MONTE_CARLO_RUNS, seed: int = RANDOM_SEED):
    """
    Simulate each strategy `n_runs` times and summarise the race times.

    Returns:
        {name: {"mean", "std", "median", "p5", "p95", "times"}}
    """
    rng = np.random.default_rng(seed)
    results = {}
    for name, strategy in strategies.items():
        times = [simulate_race(params, strategy, base_pace, rng) for _ in range(n_runs)]
        results[name] = {
            "mean": float(np.mean(times)),
            "std": float(np.std(times)),
            "median": float(np.median(times)),
            "p5": float(np.percentile(times, 5)),
            "p95": float(np.percentile(times, 95)),
            "times": times,
        }
    return results
