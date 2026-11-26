"""Tests for the lap-time model and the Monte Carlo race simulation."""

from dataclasses import replace

import numpy as np
import pytest

from src.params import CompoundDeg
from src.simulation import (
    monte_carlo_comparison, predict_lap_time, simulate_race, tyre_wear,
)

ONE_STOP = [("SOFT", 20), ("HARD", 37)]
TWO_STOP = [("SOFT", 15), ("SOFT", 15), ("HARD", 27)]


class TestTyreWear:
    def test_linear_before_the_breakpoint(self, params):
        assert tyre_wear(params, "HARD", 10) == pytest.approx(10 * 0.05)

    def test_hinge_applies_after_breakpoint(self, params):
        assert tyre_wear(params, "HARD", 25) == pytest.approx(20 * 0.05 + 5 * 0.12)

    def test_compound_without_a_hinge_stays_linear(self, params):
        assert tyre_wear(params, "SOFT", 30) == pytest.approx(30 * 0.10)

    def test_new_tyre_has_no_wear(self, params):
        assert tyre_wear(params, "SOFT", 0) == 0.0

    def test_unknown_compound_raises(self, params):
        with pytest.raises(ValueError) as error:
            tyre_wear(params, "MEDIUM", 5)
        assert "HARD" in str(error.value) and "SOFT" in str(error.value)


class TestPredictLapTime:
    def test_heavier_car_is_slower(self, params):
        early = predict_lap_time(params, 90.0, "HARD", tyre_age=5, race_lap=2)
        late = predict_lap_time(params, 90.0, "HARD", tyre_age=5, race_lap=50)
        assert early - late == pytest.approx(0.03 * 48)

    def test_last_lap_on_reference_compound_is_base_pace_plus_wear(self, params):
        lap = predict_lap_time(params, 90.0, "HARD", tyre_age=10, race_lap=57)
        assert lap == pytest.approx(90.0 + 10 * 0.05)

    def test_compound_offset_is_applied(self, params):
        hard = predict_lap_time(params, 90.0, "HARD", tyre_age=5, race_lap=30)
        soft = predict_lap_time(params, 90.0, "SOFT", tyre_age=5, race_lap=30)
        assert soft - hard == pytest.approx(-0.6 + 5 * (0.10 - 0.05))

    def test_new_tyre_effect_only_on_first_two_laps_of_new_set(self, params):
        def effect(tyre_age, fitted_new=True):
            with_effect = predict_lap_time(params, 90.0, "HARD", tyre_age, 30, fitted_new)
            without = predict_lap_time(
                replace(params, new_tyre_effect=0.0), 90.0, "HARD", tyre_age, 30, fitted_new
            )
            return with_effect - without

        assert effect(0) == pytest.approx(-0.3)
        assert effect(1) == pytest.approx(-0.3)
        assert effect(2) == pytest.approx(0.0)
        assert effect(0, fitted_new=False) == pytest.approx(0.0)


class TestSimulateRace:
    def test_noise_free_matches_sum_of_predictions(self, params):
        quiet = replace(params, lap_noise_std=0.0)
        expected = quiet.pit_loss
        for lap in range(1, 21):
            expected += predict_lap_time(quiet, 90.0, "SOFT", lap - 1, lap)
        for lap in range(21, 58):
            expected += predict_lap_time(quiet, 90.0, "HARD", lap - 21, lap)
        total = simulate_race(quiet, ONE_STOP, 90.0, np.random.default_rng(0))
        assert total == pytest.approx(expected)

    def test_extra_stop_costs_pit_loss(self, params):
        flat = replace(
            params,
            lap_noise_std=0.0,
            new_tyre_effect=0.0,
            compound_offset={"HARD": 0.0, "SOFT": 0.0},
            deg={
                "HARD": CompoundDeg(0.0, None, None),
                "SOFT": CompoundDeg(0.0, None, None),
            },
        )
        rng = np.random.default_rng(0)
        one = simulate_race(flat, ONE_STOP, 90.0, rng)
        two = simulate_race(flat, TWO_STOP, 90.0, rng)
        assert two - one == pytest.approx(flat.pit_loss)

    def test_stint_sum_mismatch_raises(self, params):
        with pytest.raises(ValueError):
            simulate_race(params, [("SOFT", 20), ("HARD", 30)], 90.0, np.random.default_rng(0))

    def test_unfitted_compound_raises(self, params):
        with pytest.raises(ValueError):
            simulate_race(params, [("MEDIUM", 20), ("HARD", 37)], 90.0, np.random.default_rng(0))


class TestMonteCarloComparison:
    def test_same_seed_same_result(self, params):
        strategies = {"one": ONE_STOP, "two": TWO_STOP}
        first = monte_carlo_comparison(params, strategies, 90.0, n_runs=50, seed=7)
        second = monte_carlo_comparison(params, strategies, 90.0, n_runs=50, seed=7)
        assert first["one"]["times"] == second["one"]["times"]
        assert first["two"]["mean"] == second["two"]["mean"]

    def test_result_structure(self, params):
        result = monte_carlo_comparison(params, {"one": ONE_STOP}, 90.0, n_runs=50)["one"]
        assert set(result) == {"mean", "std", "median", "p5", "p95", "times"}
        assert len(result["times"]) == 50
        assert result["p5"] <= result["median"] <= result["p95"]

    def test_spread_reflects_lap_noise(self, params):
        result = monte_carlo_comparison(params, {"one": ONE_STOP}, 90.0, n_runs=400)["one"]
        # 57 independent laps of 0.3 s noise -> about 0.3 * sqrt(57) = 2.26 s
        assert result["std"] == pytest.approx(0.3 * np.sqrt(57), rel=0.15)


class TestStrategyInput:
    @pytest.mark.parametrize("strategy", [
        [("SOFT", -10), ("HARD", 67)],
        [("SOFT", 0), ("HARD", 57)],
    ])
    def test_stint_must_be_at_least_one_lap(self, params, strategy):
        with pytest.raises(ValueError, match="at least 1 lap"):
            simulate_race(params, strategy, 90.0, np.random.default_rng(0))

    def test_empty_strategy_raises(self, params):
        with pytest.raises(ValueError):
            simulate_race(params, [], 90.0, np.random.default_rng(0))
