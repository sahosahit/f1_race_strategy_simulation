"""Tests for the fitted-parameter container."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.params import CompoundDeg, RaceParams, load_params, save_params


def _params():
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
        n_laps_fitted={"HARD": 500, "SOFT": 300, "MEDIUM": 8},
    )


def test_dict_round_trip_preserves_everything():
    params = _params()
    assert RaceParams.from_dict(params.to_dict()) == params


def test_file_round_trip_preserves_a_compound_without_a_hinge(tmp_path):
    path = tmp_path / "p.json"
    save_params(_params(), path)
    loaded = RaceParams.from_dict(__import__("json").loads(path.read_text()))
    assert loaded == _params()
    assert loaded.deg["SOFT"].breakpoint is None


def test_loading_an_unknown_race_fails_clearly():
    with pytest.raises(FileNotFoundError):
        load_params("nope")
