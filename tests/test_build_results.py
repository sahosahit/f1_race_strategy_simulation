"""Tests for the worked strategy example and the README rendering helpers."""

from dataclasses import replace

import pytest

from scripts.build_results import (
    _wear_text, best_alternative, bootstrap_gap, expected_race_time, max_stint_lengths,
)
from src.calibration import calibrate
from tests.synthetic import make_race


def test_best_alternative_stays_within_the_tyre_ages_seen(params):
    caps = {"HARD": 30, "SOFT": 20}
    strategy = best_alternative(params, caps, exclude=[[("SOFT", 20), ("HARD", 37)]])
    assert sum(length for _, length in strategy) == params.total_laps
    assert all(8 <= length <= caps[compound] for compound, length in strategy)
    assert len({compound for compound, _ in strategy}) >= 2


def test_best_alternative_is_the_fastest_allowed(params):
    caps = {"HARD": 40, "SOFT": 25}
    best = best_alternative(params, caps, exclude=[])
    other = [("SOFT", 20), ("HARD", 37)]
    assert expected_race_time(params, best, 90.0) <= expected_race_time(params, other, 90.0)


def test_best_alternative_is_none_when_nothing_fits(params):
    assert best_alternative(params, {"HARD": 10, "SOFT": 10}, exclude=[]) is None


def test_max_stint_lengths_come_from_clean_laps():
    race = make_race()
    caps = max_stint_lengths(race, calibrate(race))
    assert set(caps) == {"HARD", "MEDIUM"}
    assert caps["HARD"] == race.loc[race["Compound"] == "HARD", "TyreLife"].max() + 1


def test_bootstrap_gap_is_reproducible_and_ordered():
    race = make_race()
    a, b = [("MEDIUM", 20), ("HARD", 37)], [("MEDIUM", 15), ("HARD", 21), ("MEDIUM", 21)]
    first = bootstrap_gap(race, a, b, n_resamples=20, seed=1)
    assert first == bootstrap_gap(race, a, b, n_resamples=20, seed=1)
    assert first["p5"] <= first["median"] <= first["p95"]
    assert 0.0 <= first["share_first_faster"] <= 1.0


def test_wear_text_talks_about_tyre_age(params):
    text = _wear_text(replace(params, n_laps_fitted={"HARD": 500, "SOFT": 300}))
    assert "after tyre age 20" in text
    assert "after lap" not in text
