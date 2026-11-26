"""Calibration should recover the parameters that generated a synthetic race."""

from dataclasses import replace

import pytest

from src.calibration import calibrate, clean_laps, driver_pace
from src.params import CompoundDeg
from tests.synthetic import TRUTH, default_strategies, driver_name, make_race


@pytest.fixture(scope="module")
def race():
    return make_race()


@pytest.fixture(scope="module")
def fitted(race):
    return calibrate(race)


class TestRecoversKnownParameters:
    def test_fuel_effect(self, fitted):
        assert fitted.fuel_effect == pytest.approx(TRUTH.fuel_effect, abs=0.01)

    def test_linear_wear_rates(self, fitted):
        assert fitted.deg["HARD"].rate == pytest.approx(0.05, abs=0.02)
        assert fitted.deg["MEDIUM"].rate == pytest.approx(0.08, abs=0.02)

    def test_compound_offset_is_relative_to_the_most_used_compound(self, fitted):
        assert fitted.compound_offset["HARD"] == 0.0
        assert fitted.compound_offset["MEDIUM"] == pytest.approx(-0.4, abs=0.15)

    def test_new_tyre_effect(self, fitted):
        assert fitted.new_tyre_effect == pytest.approx(-0.3, abs=0.15)

    def test_lap_noise(self, fitted):
        assert fitted.lap_noise_std == pytest.approx(0.3, abs=0.05)

    def test_pit_loss(self, fitted):
        assert fitted.pit_loss == pytest.approx(22.0, abs=0.5)

    def test_race_identity(self, fitted):
        assert fitted.race == "synthetic"
        assert fitted.total_laps == 57


class TestHinge:
    def test_planted_hinge_is_found(self, fitted):
        hard = fitted.deg["HARD"]
        assert hard.breakpoint == pytest.approx(20, abs=2)
        assert hard.rate_after == pytest.approx(0.15, abs=0.03)

    def test_compound_generated_without_a_hinge_gets_none(self, fitted):
        medium = fitted.deg["MEDIUM"]
        assert medium.breakpoint is None and medium.rate_after is None

    def test_linear_truth_gives_no_hinge_anywhere(self):
        linear = replace(TRUTH, deg={**TRUTH.deg, "HARD": CompoundDeg(0.05, None, None)})
        fitted = calibrate(make_race(linear, seed=3))
        assert all(deg.breakpoint is None for deg in fitted.deg.values())


class TestThinData:
    def test_compound_with_too_few_laps_is_not_fitted(self):
        strategies = default_strategies()
        strategies[0] = [("SOFT", 17), ("HARD", 40)]
        strategies[2] = [("SOFT", 17), ("HARD", 40)]
        fitted = calibrate(make_race(strategies=strategies))
        assert "SOFT" not in fitted.deg
        assert "SOFT" not in fitted.compound_offset
        assert fitted.n_laps_fitted["SOFT"] == 30

    def test_negative_fuel_estimate_is_clipped_with_a_warning(self):
        backwards = replace(TRUTH, fuel_effect=-0.05)
        with pytest.warns(RuntimeWarning, match="fuel"):
            fitted = calibrate(make_race(backwards))
        assert fitted.fuel_effect == 0.0


class TestExcludeDrivers:
    def test_matches_dropping_the_rows_first(self, race):
        name = driver_name(4)
        excluded = calibrate(race, exclude_drivers=[name])
        dropped = calibrate(race[race["Driver"] != name])
        assert excluded == dropped


class TestCleanLaps:
    def test_removes_pit_laps_lap_one_and_neutralised_laps(self, race):
        race = race.copy()
        race.loc[race["LapNumber"] == 30, "Neutralised"] = True
        clean = clean_laps(race)
        assert not clean["IsPitInLap"].any()
        assert not clean["IsPitOutLap"].any()
        assert (clean["LapNumber"] != 1).all()
        assert (clean["LapNumber"] != 30).all()

    def test_drops_a_very_slow_lap_but_keeps_a_slightly_slow_one(self, race):
        race = race.copy()
        name = driver_name(0)
        slow = (race["Driver"] == name) & (race["LapNumber"] == 5)
        slightly = (race["Driver"] == name) & (race["LapNumber"] == 6)
        race.loc[slow, "LapTimeSec"] *= 1.20
        race.loc[slightly, "LapTimeSec"] *= 1.03
        clean = clean_laps(race)
        kept = set(clean.loc[clean["Driver"] == name, "LapNumber"])
        assert 5 not in kept
        assert 6 in kept


class TestDriverPace:
    def test_recovers_each_drivers_base_pace(self, race, fitted):
        clean = clean_laps(race)
        for index in (0, 7, 19):
            laps = clean[clean["Driver"] == driver_name(index)]
            assert driver_pace(fitted, laps) == pytest.approx(90.0 + 0.1 * index, abs=0.25)
