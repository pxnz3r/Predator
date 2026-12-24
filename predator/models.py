# The models we compare and the settings we try for each one.

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from predator.data import RANDOM_STATE
from predator.style import BLUE, GREEN, PINK, PURPLE, RED

DECISION_TREE = "Decision Tree"
KNN = "KNN"
KNN_UNDERSAMPLED = "KNN (undersampled)"
NAIVE_BAYES = "Naive Bayes (baseline)"
XGBOOST = "XGBoost (benchmark)"

MODEL_NAMES = [DECISION_TREE, KNN, KNN_UNDERSAMPLED, NAIVE_BAYES, XGBOOST]

# File name used to save each model
MODEL_FILE_NAMES = {
    DECISION_TREE: "decision_tree.joblib",
    KNN: "knn.joblib",
    KNN_UNDERSAMPLED: "knn_undersampled.joblib",
    NAIVE_BAYES: "naive_bayes.joblib",
    XGBOOST: "xgboost_benchmark.joblib",
}

MODEL_ROLES = {
    DECISION_TREE: "Main (course)",
    KNN: "Main (course)",
    KNN_UNDERSAMPLED: "Main (course)",
    NAIVE_BAYES: "Baseline",
    XGBOOST: "Benchmark (beyond course)",
}

# Each model has the same color in every plot
MODEL_COLORS = {
    DECISION_TREE: RED,
    KNN: BLUE,
    KNN_UNDERSAMPLED: PINK,
    NAIVE_BAYES: GREEN,
    XGBOOST: PURPLE,
}

# Different line styles help people who cannot see all the colors
MODEL_LINES = {
    DECISION_TREE: "-",
    KNN: "--",
    KNN_UNDERSAMPLED: "-.",
    NAIVE_BAYES: ":",
    XGBOOST: "-",
}


# Create a new untrained model from its name
def make_model(model_name, scale_pos_weight):
    # Asks yes/no questions and picks the question with the highest information gain
    # class_weight="balanced" makes mistakes on the few buyers count more
    if model_name == DECISION_TREE:
        return DecisionTreeClassifier(criterion="entropy", class_weight="balanced", random_state=RANDOM_STATE)

    # Finds the k most similar training sessions and lets them vote
    if model_name in [KNN, KNN_UNDERSAMPLED]:
        return KNeighborsClassifier()

    # Uses Bayes' theorem and assumes the features do not depend on each other
    if model_name == NAIVE_BAYES:
        return GaussianNB()

    # Builds many small trees, where each new tree fixes the mistakes of the earlier ones
    # scale_pos_weight makes the few buyers count more
    if model_name == XGBOOST:
        return XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    raise ValueError("Unknown model name: " + model_name)


# The settings that grid search will try for each model
def get_parameter_grids():
    # "model__" tells sklearn that the setting belongs to the model step of the pipeline
    tree_grid = {
        "model__max_depth": [3, 5, 7, 10, 15],
        "model__min_samples_split": [2, 10, 20, 50],
        "model__min_samples_leaf": [1, 5, 10, 20],
    }

    # Only odd values of k (1, 3, 5 ... 31), so a vote cannot end in a tie
    knn_grid = {
        "model__n_neighbors": list(range(1, 32, 2)),
        "model__weights": ["uniform", "distance"],
        "model__metric": ["euclidean", "manhattan"],
    }

    xgboost_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.03, 0.1, 0.3],
    }

    # Naive Bayes is the simple baseline, so it is not tuned
    return {
        DECISION_TREE: tree_grid,
        KNN: knn_grid,
        KNN_UNDERSAMPLED: knn_grid,
        NAIVE_BAYES: {},
        XGBOOST: xgboost_grid,
    }


# Tree models do not need scaled numbers, the other models do
def uses_scaling(model_name):
    return model_name not in [DECISION_TREE, XGBOOST]
