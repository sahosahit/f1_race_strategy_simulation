"""
FastAPI service for the F1 race strategy simulation.

Serves the lap-time parameters fitted for one race (RACE_SLUG, default
2023_bahrain) and runs Monte Carlo strategy comparisons on them.
"""

import os
import sys

import numpy as np
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import MONTE_CARLO_RUNS, RANDOM_SEED
from src.degradation_model import get_degradation_curve
from src.params import load_params
from src.simulation import monte_carlo_comparison, simulate_race

PARAMS = load_params(os.environ.get("RACE_SLUG", "2023_bahrain"))
OPTIMIZE_RUNS = 200

BASE_PACE_HELP = (
    "Lap time in seconds on the reference compound with an empty tank and no "
    "tyre wear. It shifts every strategy equally, so it does not change which "
    "strategy is faster."
)

app = FastAPI(
    title="F1 Race Strategy Simulation API",
    description="Monte Carlo pit strategy comparison on lap-time parameters fitted from race data",
    version="2.0.0",
)


class RaceSimRequest(BaseModel):
    strategy: list[list]  # [["SOFT", 20], ["HARD", 37]]
    base_pace: float = Field(90.0, description=BASE_PACE_HELP)


class CompareRequest(BaseModel):
    strategies: dict[str, list[list]]
    base_pace: float = Field(90.0, description=BASE_PACE_HELP)
    n_runs: int = Field(1000, ge=1, le=20000)


class OptimizeRequest(BaseModel):
    first_compound: str
    second_compound: str
    base_pace: float = Field(90.0, description=BASE_PACE_HELP)
    min_pit_lap: int = 15
    max_pit_lap: int = 42


def _as_strategy(stints):
    """Turn [["SOFT", 20], ["HARD", 37]] into tuples, rejecting anything malformed."""
    strategy = []
    for stint in stints:
        if len(stint) != 2:
            raise ValueError("Each stint must be [compound, laps].")
        compound, laps = stint
        if isinstance(laps, bool) or not isinstance(laps, int):
            raise ValueError("Stint length must be a whole number of laps.")
        strategy.append((str(compound).upper(), laps))
    return strategy


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "race": PARAMS.race,
        "total_laps": PARAMS.total_laps,
        "compounds_available": sorted(PARAMS.deg),
        "monte_carlo_default_runs": MONTE_CARLO_RUNS,
    }


@app.post("/simulate/race")
async def simulate_race_endpoint(request: RaceSimRequest):
    try:
        strategy = _as_strategy(request.strategy)
        race_time = simulate_race(PARAMS, strategy, request.base_pace, np.random.default_rng())
    except ValueError as error:
        return {"error": str(error)}

    pit_stops = len(strategy) - 1
    return {
        "race_time_seconds": round(race_time, 2),
        "pit_stops": pit_stops,
        "pit_loss": round(PARAMS.pit_loss, 2),
        "pit_time_total": round(pit_stops * PARAMS.pit_loss, 2),
        "strategy": [{"compound": c, "laps": n} for c, n in strategy],
    }


@app.post("/simulate/compare")
async def simulate_compare_endpoint(request: CompareRequest):
    try:
        if not request.strategies:
            raise ValueError("Give one or more strategies to compare.")
        strategies = {name: _as_strategy(stints) for name, stints in request.strategies.items()}
        results = monte_carlo_comparison(
            PARAMS, strategies, request.base_pace, n_runs=request.n_runs
        )
    except ValueError as error:
        return {"error": str(error)}

    summary = {
        name: {key: round(r[key], 2) for key in ("mean", "std", "median", "p5", "p95")}
        for name, r in results.items()
    }
    ranked = sorted(summary, key=lambda name: summary[name]["mean"])
    return {
        "results": summary,
        "fastest_strategy": ranked[0],
        "gap_seconds": round(summary[ranked[-1]]["mean"] - summary[ranked[0]]["mean"], 2),
        "n_runs": request.n_runs,
    }


@app.get("/degradation/{compound}")
async def degradation_endpoint(compound: str, max_laps: int = Query(40, ge=1, le=80)):
    compound = compound.upper()
    try:
        curve = get_degradation_curve(PARAMS, compound, max_laps)
    except ValueError as error:
        return {"error": str(error)}
    return {
        "compound": compound,
        "max_laps": max_laps,
        "degradation_curve": [round(float(d), 4) for d in curve],
        "fitted": PARAMS.to_dict()["deg"][compound],
        "laps_behind_fit": PARAMS.n_laps_fitted[compound],
    }


@app.post("/optimize")
async def optimize_pit_lap(request: OptimizeRequest):
    """Sweep the pit lap of a one-stop race and return the fastest."""
    first, second = request.first_compound.upper(), request.second_compound.upper()
    rng = np.random.default_rng(RANDOM_SEED)
    sweep = []
    try:
        for pit_lap in range(request.min_pit_lap, request.max_pit_lap + 1):
            if PARAMS.total_laps - pit_lap < 5:
                continue
            strategy = [(first, pit_lap), (second, PARAMS.total_laps - pit_lap)]
            times = [
                simulate_race(PARAMS, strategy, request.base_pace, rng)
                for _ in range(OPTIMIZE_RUNS)
            ]
            sweep.append({"pit_lap": pit_lap, "mean_time": round(float(np.mean(times)), 2)})
    except ValueError as error:
        return {"error": str(error)}
    if not sweep:
        return {"error": "No pit lap in the requested window leaves a second stint of 5+ laps."}

    best = min(sweep, key=lambda row: row["mean_time"])
    return {
        "optimal_pit_lap": best["pit_lap"],
        "optimal_race_time": best["mean_time"],
        "strategy": f"{first}({best['pit_lap']}) → {second}({PARAMS.total_laps - best['pit_lap']})",
        "sweep_results": sweep,
    }


@app.get("/config")
async def get_config():
    return {
        "parameters": PARAMS.to_dict(),
        "simulation": {"monte_carlo_runs": MONTE_CARLO_RUNS, "random_seed": RANDOM_SEED},
    }
