"""Tests for the tyre wear curve helper."""

import pytest

from src.degradation_model import get_degradation_curve


def test_curve_has_one_value_per_lap(params):
    assert len(get_degradation_curve(params, "HARD", max_laps=30)) == 30


def test_curve_starts_at_zero_and_never_falls(params):
    curve = get_degradation_curve(params, "HARD", max_laps=35)
    assert curve[0] == 0.0
    assert all(later >= earlier for earlier, later in zip(curve, curve[1:]))


def test_curve_steepens_after_the_breakpoint(params):
    curve = get_degradation_curve(params, "HARD", max_laps=30)
    assert curve[25] - curve[24] == pytest.approx(0.12)
    assert curve[10] - curve[9] == pytest.approx(0.05)
