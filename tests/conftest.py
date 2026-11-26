"""Shared test fixtures."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.params import CompoundDeg, RaceParams


@pytest.fixture
def params():
    """A small, known parameter set: HARD is the reference and has a hinge."""
    return RaceParams(
        race="test_race",
        total_laps=57,
        fuel_effect=0.03,
        compound_offset={"HARD": 0.0, "SOFT": -0.6},
        deg={
            "HARD": CompoundDeg(rate=0.05, breakpoint=20, rate_after=0.12),
            "SOFT": CompoundDeg(rate=0.10, breakpoint=None, rate_after=None),
        },
        new_tyre_effect=-0.3,
        pit_loss=22.0,
        lap_noise_std=0.3,
        n_laps_fitted={"HARD": 500, "SOFT": 300},
    )
