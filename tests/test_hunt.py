# Tests that a visit to the hunt's shop is judged correctly.

import datetime
import json

import pytest

from predator import hunt
from predator.models import DECISION_TREE, MODEL_NAMES
from predator.predict import load_model_by_name, prepare_session
from predator.train import load_model_info

TODAY = datetime.date(2026, 12, 24)


# Load the saved models once for all the tests
@pytest.fixture(scope="module")
def saved():
    model_info = load_model_info()
    models = {}
    for model_name in MODEL_NAMES:
        models[model_name] = load_model_by_name(model_name, model_info)
    return model_info, models


# Make a list of visits from (page, seconds) pairs
def make_visits(pairs):
    visits = []
    for page, seconds in pairs:
        visits.append({"page": page, "seconds": seconds})
    return visits


BUYER = make_visits([("home", 6.2), ("lamp", 11.0), ("chair", 5.0), ("cart", 4.1)])
LOOKER = make_visits([("home", 5.0), ("jug", 4.0), ("pear", 3.5)])


# The last step of the path must be exactly what the tree predicts
def test_path_ends_at_the_tree_probability(saved):
    model_info, models = saved
    for visits in [BUYER, LOOKER]:
        result = hunt.judge_visits(visits, False, TODAY, model_info, models)
        session = prepare_session(hunt.make_session(visits, False, TODAY, model_info))
        expected = models[DECISION_TREE].predict_proba(session)[0, 1]
        assert result["path"][-1]["after"] == pytest.approx(expected)
        assert result["probability"] == pytest.approx(expected)
        assert result["replay"][-1]["probability"] == pytest.approx(expected)
        for i in range(1, len(result["path"])):
            assert result["path"][i]["before"] == result["path"][i - 1]["after"]


# Apply the change named in the escape text and check the verdict really flips
def test_escape_flips_the_verdict(saved):
    model_info, models = saved
    for visits in [BUYER, LOOKER]:
        result = hunt.judge_visits(visits, False, TODAY, model_info, models)
        text = result["escape"]["text"]
        flipped = None
        for change, changed in hunt.possible_changes(visits, result["caught"]):
            if text.startswith(change + " and"):
                flipped = changed
        again = hunt.judge_visits(flipped, False, TODAY, model_info, models)
        assert again["caught"] != result["caught"]
        assert again["probability"] == pytest.approx(result["escape"]["probability"])


# A visitor who opens the cart is caught and a short glance is not
def test_the_two_example_visitors(saved):
    model_info, models = saved
    assert hunt.judge_visits(BUYER, False, TODAY, model_info, models)["caught"]
    assert not hunt.judge_visits(LOOKER, False, TODAY, model_info, models)["caught"]


# Nonsense from the browser is dropped or clamped, never a crash
def test_bad_input(saved):
    model_info, models = saved
    for bad in [None, 5, "home", {}, [1, "x", None], [{"page": [], "seconds": 1}], []]:
        assert hunt.clean_visits(bad) == []
        hunt.judge_visits(bad, False, TODAY, model_info, models)

    bad_seconds = [float("nan"), float("inf"), "3", True, None]
    for seconds in bad_seconds:
        assert hunt.clean_visits([{"page": "home", "seconds": seconds}]) == []
    assert hunt.clean_visits([{"page": "home", "seconds": -5}])[0]["seconds"] == 0
    assert hunt.clean_visits([{"page": "home", "seconds": 10**400}])[0]["seconds"] == 3600
    assert hunt.clean_visits([{"page": "shed", "seconds": 1}]) == []
    assert len(hunt.clean_visits(BUYER * 100)) == 200


# Months the data never had must not crash
def test_every_month(saved):
    model_info, models = saved
    for month in range(1, 13):
        day = datetime.date(2026, month, 15)
        result = hunt.judge_visits(BUYER, True, day, model_info, models)
        assert 0 <= result["probability"] <= 1


# The result goes to the page as JSON, with the same iris for the same visit
def test_result_is_complete(saved):
    model_info, models = saved
    first = hunt.judge_visits(BUYER, False, TODAY, model_info, models, "a1")
    second = hunt.judge_visits(BUYER, False, TODAY, model_info, models, "a2")
    json.dumps(first, allow_nan=False)
    assert first["id"] == "a1"
    assert first["iris"] == second["iris"]
    assert len(first["iris"]) == 60
    assert first["iris"].isdigit()
    assert first["seconds"] == 26.3
    names = []
    for entry in first["pack"]:
        names.append(entry["name"])
    assert names == MODEL_NAMES
    assert len(first["clues"]) <= 3
