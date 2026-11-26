"""
Fitted lap-time parameters for one race.

Everything the simulator needs to predict a lap time lives here, and every
value is produced by src.calibration from lap data. Nothing is typed in by
hand, so the numbers can always be traced back to the data behind them.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARAMS_DIR = os.path.join(REPO_ROOT, "params")


@dataclass(frozen=True)
class CompoundDeg:
    """How one tyre compound loses pace as it ages."""

    rate: float                  # seconds lost per lap of tyre age
    breakpoint: int | None       # tyre age where wear speeds up, if it does
    rate_after: float | None     # seconds lost per lap beyond the breakpoint


@dataclass(frozen=True)
class RaceParams:
    race: str
    total_laps: int
    fuel_effect: float                  # seconds per lap of fuel still to burn (>= 0)
    compound_offset: dict[str, float]   # seconds vs the reference compound (offset 0)
    deg: dict[str, CompoundDeg]
    new_tyre_effect: float              # seconds added on the first laps of a new set
    pit_loss: float                     # seconds lost by making one pit stop
    lap_noise_std: float                # lap-to-lap scatter the model does not explain
    n_laps_fitted: dict[str, int]       # clean laps per compound behind the fit

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RaceParams":
        fields = dict(data)
        fields["deg"] = {
            compound: CompoundDeg(**values) for compound, values in data["deg"].items()
        }
        return cls(**fields)


def params_path(slug: str) -> str:
    return os.path.join(PARAMS_DIR, f"{slug}.json")


def save_params(params: RaceParams, path) -> None:
    directory = os.path.dirname(str(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(params.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_params(slug: str) -> RaceParams:
    """Read the fitted parameters for a race from params/<slug>.json."""
    with open(params_path(slug)) as handle:
        return RaceParams.from_dict(json.load(handle))
