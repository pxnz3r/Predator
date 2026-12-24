# Predicts one shopping session from a JSON file.
# Example: python -m predator.predict examples/session_buyer.json --model "Decision Tree"

import argparse
import json
import sys

import pandas as pd

from predator.data import ALL_FEATURES, NUMERICAL_FEATURES
from predator.train import MODELS_FOLDER, load_model_info, load_pipeline


# Turn the values of one session into a table with one row
def prepare_session(session_values):
    missing = []
    for feature in ALL_FEATURES:
        if feature not in session_values:
            missing.append(feature)
    if len(missing) > 0:
        raise ValueError("The session is missing these features: " + ", ".join(missing))

    row = {}
    for feature in ALL_FEATURES:
        value = session_values[feature]

        # Give every value the same type it had in the training data
        if feature in NUMERICAL_FEATURES:
            row[feature] = float(value)
        elif feature in ["Month", "VisitorType"]:
            row[feature] = str(value)
        elif feature == "Weekend":
            # Accept True and False, also when they are written as text
            text = str(value).strip().lower()
            if text not in ["true", "false"]:
                raise ValueError("Weekend must be true or false, got: " + str(value))
            row[feature] = text == "true"
        else:
            row[feature] = int(value)

    return pd.DataFrame([row])


# Read one session from a JSON file
def load_session_from_json(path):
    with open(path) as file:
        return prepare_session(json.load(file))


# Predict if the session ends in a purchase
def predict_session(pipeline, session, threshold):
    probability = float(pipeline.predict_proba(session)[0, 1])
    if probability >= 0.5:
        label = "purchase"
    else:
        label = "no purchase"

    return {
        "label": label,
        "probability": probability,
        "threshold": threshold,
        "passes_threshold": probability >= threshold,
    }


# Load a saved model by its name
def load_model_by_name(model_name, model_info):
    model_files = model_info["model_files"]
    if model_name not in model_files:
        raise ValueError("Unknown model. Choose one of: " + ", ".join(model_files))
    return load_pipeline(MODELS_FOLDER + "/" + model_files[model_name])


# Read the command, predict the session and print the result
def main():
    parser = argparse.ArgumentParser(description="Predict whether a shopping session ends in a purchase.")
    parser.add_argument("session_file", help="JSON file with the 17 feature values")
    parser.add_argument("--model", help="model name (default: the best model)")
    arguments = parser.parse_args()

    try:
        model_info = load_model_info()
        model_name = arguments.model
        if model_name is None:
            model_name = model_info["best_model"]
        pipeline = load_model_by_name(model_name, model_info)
        session = load_session_from_json(arguments.session_file)
    except (FileNotFoundError, ValueError, TypeError) as error:
        print("Error:", error)
        return 1

    threshold = model_info["thresholds"][model_name]["best_profit"]
    result = predict_session(pipeline, session, threshold)

    if result["passes_threshold"]:
        decision = "YES - send the discount offer"
    else:
        decision = "NO - do not send the offer"

    print("Model:                ", model_name)
    print("Prediction (0.5 cut): ", result["label"].upper())
    print(f"Purchase probability:  {result['probability']:.1%}")
    print(f"Business threshold:    {threshold:.2f} -> {decision}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
