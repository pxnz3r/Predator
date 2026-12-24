# Tests that one session gives a valid prediction.

import pytest
from helpers import get_small_sample

from predator.data import ALL_FEATURES, TARGET_COLUMN
from predator.models import make_model
from predator.predict import load_session_from_json, predict_session, prepare_session
from predator.preprocess import build_pipeline


# Train a Decision Tree on the small sample
def train_small_tree():
    small_sample = get_small_sample()
    pipeline = build_pipeline(make_model("Decision Tree", 5.0), scale_numbers=False)
    pipeline.fit(small_sample[ALL_FEATURES], small_sample[TARGET_COLUMN])
    return pipeline


# The example file should become one row with all 17 features
def test_example_file_loads_as_one_row():
    session = load_session_from_json("examples/session_buyer.json")
    assert session.shape == (1, len(ALL_FEATURES))
    assert list(session.columns) == ALL_FEATURES


# The result should have a label, a probability and a decision
def test_prediction_output_is_valid():
    small_tree = train_small_tree()
    session = load_session_from_json("examples/session_buyer.json")
    result = predict_session(small_tree, session, threshold=0.4)
    assert result["label"] in ["purchase", "no purchase"]
    assert 0 <= result["probability"] <= 1
    assert result["passes_threshold"] == (result["probability"] >= 0.4)


# The error should name the features that are missing
def test_missing_feature_is_reported():
    with pytest.raises(ValueError) as error:
        prepare_session({"Month": "Nov"})
    assert "PageValues" in str(error.value)


# Weekend can also be the text "true"
def test_weekend_text_is_understood():
    session_values = load_session_from_json("examples/session_buyer.json").iloc[0].to_dict()
    session_values["Weekend"] = "true"
    assert bool(prepare_session(session_values)["Weekend"].iloc[0]) is True
