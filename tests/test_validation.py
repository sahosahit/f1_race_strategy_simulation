"""Tests for leave-one-driver-out validation."""

import pandas as pd
import pytest

from src.validation import validate_all, validate_race
from tests.synthetic import TRUTH, default_strategies, driver_name, make_race


@pytest.fixture(scope="module")
def race():
    return make_race()


@pytest.fixture(scope="module")
def result(race):
    return validate_race(race)


def test_model_beats_the_baseline_on_data_it_generated(result):
    assert result["model_mae"] < 0.35
    assert result["model_mae"] < result["baseline_mae"]


def test_reports_what_was_scored(result):
    assert result["race"] == "synthetic"
    assert result["n_drivers"] == len(result["per_driver"]) == 20
    assert result["n_laps"] == sum(d["n_laps"] for d in result["per_driver"])
    assert result["skipped_drivers"] == []
    assert result["model_total_err_pct_median"] < result["baseline_total_err_pct_median"]


def test_one_stint_driver_is_skipped_not_scored():
    strategies = default_strategies()
    strategies[5] = [("HARD", 57)]
    result = validate_race(make_race(strategies=strategies))
    assert driver_name(5) in result["skipped_drivers"]
    assert driver_name(5) not in [d["driver"] for d in result["per_driver"]]
    assert result["n_drivers"] == 19


def test_driver_with_a_short_first_stint_is_skipped():
    strategies = default_strategies()
    strategies[3] = [("MEDIUM", 7), ("HARD", 50)]  # 5 clean laps before the stop
    result = validate_race(make_race(strategies=strategies))
    assert driver_name(3) in result["skipped_drivers"]


def test_later_stints_of_the_held_out_driver_do_not_leak_into_their_prediction(race, result):
    name = driver_name(2)
    tampered = race.copy()
    later = (tampered["Driver"] == name) & (tampered["Stint"] > 1)
    tampered.loc[later, "LapTimeSec"] += 3.0
    before = next(d for d in result["per_driver"] if d["driver"] == name)
    after = next(d for d in validate_race(tampered)["per_driver"] if d["driver"] == name)
    # Same predictions, actual laps 3 s slower: the error moves by exactly 3 s.
    assert after["mean_error"] - before["mean_error"] == pytest.approx(3.0, abs=1e-6)


def test_validate_all_weights_races_by_laps_scored(monkeypatch):
    small = make_race(strategies=default_strategies(n_drivers=12), seed=1, race="small")
    large = make_race(seed=2, race="large")
    tables = {"small": small, "large": large}
    monkeypatch.setattr("src.validation.load_race", lambda slug: tables[slug])
    result = validate_all(["small", "large"])
    races = {r["race"]: r for r in result["races"]}
    total = races["small"]["n_laps"] + races["large"]["n_laps"]
    expected = (
        races["small"]["model_mae"] * races["small"]["n_laps"]
        + races["large"]["model_mae"] * races["large"]["n_laps"]
    ) / total
    assert result["overall"]["model_mae"] == pytest.approx(expected)
    assert result["overall"]["n_laps"] == total
    assert result["overall"]["n_races"] == 2
    assert result["overall"]["n_drivers"] == 32


def test_model_beats_the_fuel_only_baseline_on_data_it_generated(result):
    # The fuel-only baseline knows the car gets lighter but has no tyre model.
    assert result["model_mae"] < result["fuel_baseline_mae"]
    assert all("fuel_baseline_mae" in d for d in result["per_driver"])
