# Checks if the differences between the models are real or just luck.

import math

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from predator.data import RANDOM_STATE
from predator.evaluate import OUTPUTS_FOLDER, get_purchase_probabilities


# Find the range that each score falls in 95% of the time
def bootstrap_confidence_intervals(test_target, probabilities):
    test_target = np.array(test_target)
    predictions = (probabilities >= 0.5).astype(int)
    random_generator = np.random.default_rng(RANDOM_STATE)
    size = len(test_target)

    # Make 1000 new test sets by picking random sessions, and score each one
    # The same session can be picked more than once
    f1_scores = []
    auc_scores = []
    for _ in range(1000):
        rows = random_generator.integers(0, size, size=size)
        f1_scores.append(f1_score(test_target[rows], predictions[rows], zero_division=0))
        auc_scores.append(roc_auc_score(test_target[rows], probabilities[rows]))

    # Cut off the lowest 2.5% and the highest 2.5%
    return {
        "f1_low": np.percentile(f1_scores, 2.5),
        "f1_high": np.percentile(f1_scores, 97.5),
        "roc_auc_low": np.percentile(auc_scores, 2.5),
        "roc_auc_high": np.percentile(auc_scores, 97.5),
    }


# McNemar's test: compare two models on the sessions where only one of them is right
def mcnemar_test(test_target, predictions_a, predictions_b):
    test_target = np.array(test_target)
    a_right = predictions_a == test_target
    b_right = predictions_b == test_target
    only_a_right = int((a_right & ~b_right).sum())
    only_b_right = int((b_right & ~a_right).sum())

    # Both models are right and wrong on the same sessions, so there is no difference
    if only_a_right + only_b_right == 0:
        return {"a_right_b_wrong": 0, "b_right_a_wrong": 0, "statistic": 0.0, "p_value": 1.0}

    # A small p-value (below 0.05) means the difference is probably not luck
    statistic = (abs(only_a_right - only_b_right) - 1) ** 2 / (only_a_right + only_b_right)
    p_value = math.erfc(math.sqrt(statistic / 2))
    return {
        "a_right_b_wrong": only_a_right,
        "b_right_a_wrong": only_b_right,
        "statistic": statistic,
        "p_value": p_value,
    }


# Run both checks and save the tables
def run_significance_analysis(models, comparison_table, test_features, test_target, pairs_to_compare):
    print("Calculating 95% confidence intervals...")
    probabilities = {}
    rows = []
    for i in range(len(comparison_table)):
        model_name = comparison_table["Model"].iloc[i]
        probabilities[model_name] = get_purchase_probabilities(models[model_name], test_features)
        interval = bootstrap_confidence_intervals(test_target, probabilities[model_name])
        rows.append(
            {
                "Model": model_name,
                "F1": comparison_table["F1"].iloc[i],
                "F1 95% low": interval["f1_low"],
                "F1 95% high": interval["f1_high"],
                "ROC-AUC": comparison_table["ROC-AUC"].iloc[i],
                "ROC-AUC 95% low": interval["roc_auc_low"],
                "ROC-AUC 95% high": interval["roc_auc_high"],
            }
        )
    intervals_table = pd.DataFrame(rows).round(3)
    intervals_table.to_csv(OUTPUTS_FOLDER + "/confidence_intervals.csv", index=False)

    print("McNemar's test...")
    rows = []
    for model_a, model_b in pairs_to_compare:
        predictions_a = (probabilities[model_a] >= 0.5).astype(int)
        predictions_b = (probabilities[model_b] >= 0.5).astype(int)
        result = mcnemar_test(test_target, predictions_a, predictions_b)
        rows.append(
            {
                "Model A": model_a,
                "Model B": model_b,
                "A right, B wrong": result["a_right_b_wrong"],
                "B right, A wrong": result["b_right_a_wrong"],
                "Chi-squared": round(result["statistic"], 3),
                "p-value": round(result["p_value"], 4),
                "Significant at 5%": result["p_value"] < 0.05,
            }
        )
    mcnemar_table = pd.DataFrame(rows)
    mcnemar_table.to_csv(OUTPUTS_FOLDER + "/mcnemar_tests.csv", index=False)
    return intervals_table, mcnemar_table
