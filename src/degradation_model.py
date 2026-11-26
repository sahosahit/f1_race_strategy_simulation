"""Tyre wear curves from fitted parameters."""

import numpy as np

from .params import RaceParams
from .simulation import tyre_wear


def get_degradation_curve(params: RaceParams, compound: str, max_laps: int = 40):
    """Cumulative seconds lost to wear at each tyre age from 0 to max_laps - 1."""
    return np.array([tyre_wear(params, compound, age) for age in range(max_laps)])
