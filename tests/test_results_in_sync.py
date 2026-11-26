"""The README results must be exactly what the committed results files say."""

import json
import os

from scripts.build_results import (
    README_PATH, RESULTS_DIR, load_all_params, read_results_block, render_results_block,
)
from src.config import RACES


def _load(name):
    with open(os.path.join(RESULTS_DIR, name)) as handle:
        return json.load(handle)


def test_readme_block_matches_results():
    rendered = render_results_block(
        _load("validation.json"), load_all_params(), _load("strategy_bahrain.json")
    )
    with open(README_PATH) as handle:
        assert read_results_block(handle.read()) == rendered


def test_validation_json_covers_all_races():
    assert [race["race"] for race in _load("validation.json")["races"]] == list(RACES)


def test_every_race_has_a_parameters_file():
    assert sorted(load_all_params()) == sorted(RACES)
