# Finds the best settings for each model, trains the models and saves them.

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from predator.data import RANDOM_STATE
from predator.models import (
    KNN_UNDERSAMPLED,
    MODEL_FILE_NAMES,
    MODEL_NAMES,
    XGBOOST,
    get_parameter_grids,
    make_model,
    uses_scaling,
)
from predator.preprocess import build_pipeline, undersample_training_data

MODELS_FOLDER = "models"
OUT_OF_FOLD_FILE = "oof_probabilities.csv"


# Split the training data into 5 parts that all have the same share of buyers
def make_folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# Try all the settings of one model and return the best one
def tune_model(model_name, train_features, train_target, numerical_features, categorical_features):
    # Non-buyers divided by buyers, used by XGBoost to balance the classes
    buyers = (train_target == 1).sum()
    non_buyers = (train_target == 0).sum()
    model = make_model(model_name, non_buyers / buyers)

    pipeline = build_pipeline(model, numerical_features, categorical_features, uses_scaling(model_name))
    grid = get_parameter_grids()[model_name]

    if model_name == KNN_UNDERSAMPLED:
        train_features, train_target = undersample_training_data(train_features, train_target)

    # Naive Bayes has no settings to try, so just train it
    if len(grid) == 0:
        pipeline.fit(train_features, train_target)
        return pipeline, {}

    # Train on 4 parts, test on the 5th, repeat 5 times and keep the settings with the best F1
    search = GridSearchCV(pipeline, grid, scoring="f1", cv=make_folds(), n_jobs=-1)
    search.fit(train_features, train_target)

    best_params = {}
    for name in search.best_params_:
        best_params[name.replace("model__", "")] = search.best_params_[name]
    return search.best_estimator_, best_params


# Get a probability for every training session from a model that never saw that session
def out_of_fold_probabilities(pipeline, train_features, train_target, undersample=False):
    probabilities = np.zeros(len(train_features))

    for train_rows, held_out_rows in make_folds().split(train_features, train_target):
        fold_features = train_features.iloc[train_rows]
        fold_target = train_target.iloc[train_rows]
        if undersample:
            fold_features, fold_target = undersample_training_data(fold_features, fold_target)

        # clone makes a new untrained copy with the same settings
        fold_model = clone(pipeline)
        fold_model.fit(fold_features, fold_target)

        # Column 1 is the probability of a purchase
        held_out_features = train_features.iloc[held_out_rows]
        probabilities[held_out_rows] = fold_model.predict_proba(held_out_features)[:, 1]

    return probabilities


# Tune and train all the models
def train_all_models(train_features, train_target, numerical_features=None, categorical_features=None):
    results = {}
    for model_name in MODEL_NAMES:
        print("Training", model_name)
        pipeline, best_params = tune_model(
            model_name, train_features, train_target, numerical_features, categorical_features
        )

        undersample = model_name == KNN_UNDERSAMPLED
        probabilities = out_of_fold_probabilities(pipeline, train_features, train_target, undersample)

        # A probability of 0.5 or more counts as a purchase
        predictions = (probabilities >= 0.5).astype(int)
        cv_f1 = float(f1_score(train_target, predictions))

        print("  Best settings:", best_params)
        print("  Cross-validated F1:", round(cv_f1, 3))
        results[model_name] = {
            "pipeline": pipeline,
            "best_params": best_params,
            "oof_probabilities": probabilities,
            "cv_f1": cv_f1,
        }
    return results


# Save every trained model in the models folder
def save_models(results):
    os.makedirs(MODELS_FOLDER, exist_ok=True)
    for model_name in results:
        pipeline = results[model_name]["pipeline"]
        path = MODELS_FOLDER + "/" + MODEL_FILE_NAMES[model_name]

        # XGBoost is saved in its own JSON file, because a joblib file made on Linux fails on Windows
        if model_name == XGBOOST:
            pipeline.named_steps["model"].save_model(path.replace(".joblib", ".json"))
            preprocessor = pipeline.named_steps["preprocess"]
            pipeline = Pipeline([("preprocess", preprocessor), ("model", "passthrough")])

        joblib.dump(pipeline, path)
        print("Saved", path)


# Load one saved model
def load_pipeline(path):
    pipeline = joblib.load(path)

    # "passthrough" means the model itself is in the XGBoost JSON file
    if pipeline.named_steps["model"] == "passthrough":
        model = XGBClassifier()
        model.load_model(path.replace(".joblib", ".json"))
        pipeline.steps[-1] = ("model", model)
    return pipeline


# Save the training probabilities, the app uses them to pick a new threshold
def save_out_of_fold_probabilities(results, train_target):
    table = pd.DataFrame({"Revenue": train_target.to_numpy()})
    for model_name in results:
        table[model_name] = results[model_name]["oof_probabilities"].round(4)
    table.to_csv(MODELS_FOLDER + "/" + OUT_OF_FOLD_FILE, index=False)


# Load the training probabilities
def load_out_of_fold_probabilities():
    return pd.read_csv(MODELS_FOLDER + "/" + OUT_OF_FOLD_FILE)


# Save the extra information that the app and predict.py need
def save_model_info(model_info):
    with open(MODELS_FOLDER + "/model_info.json", "w") as file:
        json.dump(model_info, file, indent=2)


# Load the extra information
def load_model_info():
    path = MODELS_FOLDER + "/model_info.json"
    if not os.path.isfile(path):
        raise FileNotFoundError(path + " not found. Run python main.py first.")
    with open(path) as file:
        return json.load(file)
