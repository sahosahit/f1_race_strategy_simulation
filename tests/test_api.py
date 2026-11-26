"""Tests for the FastAPI endpoints, running on the fitted Bahrain parameters."""

import pytest
from fastapi.testclient import TestClient

from api.main import app

ALL_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def race(client):
    """Total laps and the two best-supported compounds, read from the API itself."""
    config = client.get("/config").json()
    fitted = config["parameters"]["n_laps_fitted"]
    available = client.get("/health").json()["compounds_available"]
    first, second = sorted(available, key=lambda c: -fitted[c])[:2]
    return {"total_laps": config["parameters"]["total_laps"], "a": first, "b": second,
            "available": available}


def _one_stop(race, pit_lap=20):
    return [[race["b"], pit_lap], [race["a"], race["total_laps"] - pit_lap]]


class TestHealth:
    def test_lists_only_fitted_compounds(self, client):
        data = client.get("/health").json()
        assert data["status"] == "healthy"
        assert len(data["compounds_available"]) >= 2
        assert set(data["compounds_available"]) <= ALL_COMPOUNDS
        assert data["race"] == "2023_bahrain"


class TestSimulateRace:
    def test_one_stop(self, client, race):
        response = client.post("/simulate/race", json={"strategy": _one_stop(race)})
        assert response.status_code == 200
        data = response.json()
        assert data["pit_stops"] == 1
        assert data["race_time_seconds"] > 0
        assert data["pit_time_total"] == pytest.approx(data["pit_loss"])

    def test_stint_laps_must_cover_the_race(self, client, race):
        strategy = [[race["a"], 10], [race["b"], 10]]
        assert "error" in client.post("/simulate/race", json={"strategy": strategy}).json()

    def test_unfitted_compound_returns_error(self, client, race):
        missing = sorted(ALL_COMPOUNDS - set(race["available"]))
        if not missing:
            pytest.skip("every compound is fitted for this race")
        strategy = [[missing[0], 20], [race["a"], race["total_laps"] - 20]]
        data = client.post("/simulate/race", json={"strategy": strategy}).json()
        assert "error" in data
        assert race["a"] in data["error"]


class TestSimulateCompare:
    def test_compare_strategies(self, client, race):
        laps = race["total_laps"]
        response = client.post("/simulate/compare", json={
            "strategies": {
                "1-Stop": _one_stop(race),
                "2-Stop": [[race["b"], 15], [race["b"], 15], [race["a"], laps - 30]],
            },
            "n_runs": 50,
        })
        assert response.status_code == 200
        data = response.json()
        assert set(data["results"]) == {"1-Stop", "2-Stop"}
        assert data["fastest_strategy"] in data["results"]
        assert data["gap_seconds"] >= 0

    def test_same_request_gives_same_answer(self, client, race):
        body = {"strategies": {"1-Stop": _one_stop(race)}, "n_runs": 50}
        first = client.post("/simulate/compare", json=body).json()
        second = client.post("/simulate/compare", json=body).json()
        assert first == second


class TestDegradation:
    def test_curve_for_a_fitted_compound(self, client, race):
        data = client.get(f"/degradation/{race['a']}?max_laps=20").json()
        assert data["compound"] == race["a"]
        assert len(data["degradation_curve"]) == 20
        assert data["degradation_curve"][0] == 0.0

    def test_unknown_compound(self, client):
        assert "error" in client.get("/degradation/ULTRASOFT").json()


class TestOptimize:
    def test_returns_a_pit_lap_inside_the_window(self, client, race):
        response = client.post("/optimize", json={
            "first_compound": race["b"], "second_compound": race["a"],
            "min_pit_lap": 15, "max_pit_lap": 25,
        })
        assert response.status_code == 200
        data = response.json()
        assert 15 <= data["optimal_pit_lap"] <= 25
        assert len(data["sweep_results"]) == 11

    def test_unfitted_compound_returns_error(self, client, race):
        missing = sorted(ALL_COMPOUNDS - set(race["available"]))
        if not missing:
            pytest.skip("every compound is fitted for this race")
        data = client.post("/optimize", json={
            "first_compound": missing[0], "second_compound": race["a"],
        }).json()
        assert "error" in data


class TestConfig:
    def test_config_reports_fitted_parameters(self, client):
        data = client.get("/config").json()
        parameters = data["parameters"]
        assert parameters["fuel_effect"] >= 0
        assert parameters["pit_loss"] > 0
        assert "n_laps_fitted" in parameters
        assert data["simulation"]["monte_carlo_runs"] > 0


class TestMalformedInput:
    @pytest.mark.parametrize("strategy", [
        [["SOFT"], ["HARD", 57]],
        [["SOFT", "many"], ["HARD", 37]],
        [["SOFT", -10], ["HARD", 67]],
        [],
    ])
    def test_bad_strategy_is_an_error_not_a_crash(self, client, strategy):
        response = client.post("/simulate/race", json={"strategy": strategy})
        assert response.status_code == 200
        assert "error" in response.json()

    def test_compare_with_no_strategies_is_an_error(self, client):
        response = client.post("/simulate/compare", json={"strategies": {}})
        assert response.status_code == 200
        assert "error" in response.json()

    def test_fractional_stint_length_is_rejected(self, client, race):
        strategy = [[race["b"], 20.5], [race["a"], race["total_laps"] - 20.5]]
        assert "error" in client.post("/simulate/race", json={"strategy": strategy}).json()
