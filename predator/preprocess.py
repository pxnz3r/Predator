# Turns the raw session data into numbers the models can use.

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from predator.data import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, RANDOM_STATE


# Join the preprocessing and the model into one object
def build_pipeline(model, numerical_features=None, categorical_features=None, scale_numbers=True):
    if numerical_features is None:
        numerical_features = NUMERICAL_FEATURES
    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES

    # KNN compares distances, so its numbers must be on the same scale
    # Tree models do not need scaling, so their numbers are left as they are
    if scale_numbers:
        number_step = StandardScaler()
    else:
        number_step = "passthrough"

    # One-hot encoding turns Month into columns like Month_Nov that hold 1 or 0
    # A value that was not in the training data becomes all zeros
    category_step = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        [
            ("numbers", number_step, numerical_features),
            ("categories", category_step, categorical_features),
        ]
    )

    # The pipeline learns the scaling from training data only, so nothing leaks from the test data
    return Pipeline([("preprocess", preprocessor), ("model", model)])


# Get the column names after one-hot encoding
def get_feature_names(pipeline):
    names = []
    for name in pipeline.named_steps["preprocess"].get_feature_names_out():
        # sklearn adds "numbers__" or "categories__" in front, so remove it
        name = name.replace("numbers__", "").replace("categories__", "")
        names.append(name)
    return names


# Keep all buyers and the same number of random non-buyers
def undersample_training_data(train_features, train_target):
    buyers = train_features[train_target == 1]
    non_buyers = train_features[train_target == 0]
    non_buyers = non_buyers.sample(n=len(buyers), random_state=RANDOM_STATE)

    # Join both groups and shuffle the rows
    balanced_features = pd.concat([buyers, non_buyers])
    balanced_features = balanced_features.sample(frac=1, random_state=RANDOM_STATE)
    balanced_target = train_target.loc[balanced_features.index]
    return balanced_features, balanced_target
