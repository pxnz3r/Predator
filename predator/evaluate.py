# Scores the models on the test data and draws the result plots.

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from predator.data import MONTH_ORDER, save_figure
from predator.models import MODEL_COLORS, MODEL_LINES, MODEL_ROLES
from predator.style import BACKGROUND_COLOR, GRID_COLOR, RED_MAP, SOFT_TEXT_COLOR, TEXT_COLOR, add_heading

OUTPUTS_FOLDER = "outputs"


# Get the probability of a purchase for each session
def get_purchase_probabilities(pipeline, features):
    # predict_proba gives two columns: no purchase and purchase
    return pipeline.predict_proba(features)[:, 1]


# Score every model on the test data and put the scores in one table
def build_comparison_table(models, training_results, test_features, test_target, file_prefix=""):
    os.makedirs(OUTPUTS_FOLDER, exist_ok=True)
    rows = []
    reports = ""

    for model_name in models:
        probabilities = get_purchase_probabilities(models[model_name], test_features)
        predictions = (probabilities >= 0.5).astype(int)

        # Precision: how many flagged sessions really bought
        # Recall: how many real buyers were found, F1 is the balance of the two
        rows.append(
            {
                "Model": model_name,
                "Role": MODEL_ROLES[model_name],
                "CV F1": training_results[model_name]["cv_f1"],
                "Accuracy": accuracy_score(test_target, predictions),
                "Precision": precision_score(test_target, predictions, zero_division=0),
                "Recall": recall_score(test_target, predictions),
                "F1": f1_score(test_target, predictions),
                "ROC-AUC": roc_auc_score(test_target, probabilities),
            }
        )

        # Keep the detailed report of this model for the text file
        matrix = confusion_matrix(test_target, predictions)
        report = classification_report(
            test_target, predictions, target_names=["No purchase", "Purchase"], digits=3
        )
        reports = reports + model_name + "\n\n"
        reports = reports + "Confusion matrix (rows = actual, columns = predicted):\n"
        reports = reports + str(matrix) + "\n\n" + report + "\n\n"

    with open(OUTPUTS_FOLDER + "/" + file_prefix + "classification_reports.txt", "w") as file:
        file.write(reports)

    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUTPUTS_FOLDER + "/" + file_prefix + "model_comparison.csv", index=False)
    return table


# Pick the model with the highest cross-validated F1
def choose_best_model(comparison_table):
    # The test scores are not used here, because the test data is only for the final report
    sorted_table = comparison_table.sort_values("CV F1", ascending=False)
    best_model_name = sorted_table["Model"].iloc[0]
    print("Best model:", best_model_name)
    return best_model_name


# Draw the ROC curve of every model in one plot
def plot_roc_curves(
    models, test_features, test_target, filename="roc_curves.png", title="ROC curves on the test set"
):
    figure, axis = plt.subplots(figsize=(7, 6))

    for model_name in models:
        probabilities = get_purchase_probabilities(models[model_name], test_features)
        false_positive_rate, true_positive_rate, thresholds = roc_curve(test_target, probabilities)
        auc = roc_auc_score(test_target, probabilities)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            color=MODEL_COLORS[model_name],
            linestyle=MODEL_LINES[model_name],
            label=f"{model_name} (AUC = {auc:.3f})",
        )

    # A model that only guesses would be on this diagonal line
    axis.plot([0, 1], [0, 1], color=SOFT_TEXT_COLOR, linewidth=0.8, label="Random guess")
    axis.set_xlabel("False positive rate (non-buyers wrongly flagged)")
    axis.set_ylabel("True positive rate (buyers found)")
    axis.set_title(title)
    axis.legend(loc="lower right")
    return save_figure(figure, filename)


# Draw the confusion matrix of every model
def plot_confusion_matrices(models, test_features, test_target):
    model_names = list(models)
    figure, axes = plt.subplots(1, len(model_names), figsize=(4 * len(model_names), 4.6))

    for i in range(len(model_names)):
        probabilities = get_purchase_probabilities(models[model_names[i]], test_features)
        predictions = (probabilities >= 0.5).astype(int)
        matrix = confusion_matrix(test_target, predictions)

        # Color each row by its percentages, because there are far more non-buyers than buyers
        shares = matrix / matrix.sum(axis=1).reshape(2, 1)
        sns.heatmap(
            shares,
            cmap=RED_MAP,
            vmin=0,
            vmax=1,
            cbar=False,
            linewidths=4,
            linecolor=BACKGROUND_COLOR,
            xticklabels=["No buy", "Buy"],
            yticklabels=["No buy", "Buy"],
            ax=axes[i],
        )

        # Write the count and the percentage in each box
        for row in range(2):
            for column in range(2):
                text_color = TEXT_COLOR
                if shares[row][column] > 0.45:
                    text_color = "white"
                count = f"{matrix[row][column]:,}"
                share = f"{shares[row][column]:.0%}"
                axes[i].text(
                    column + 0.5,
                    row + 0.47,
                    count,
                    ha="center",
                    color=text_color,
                    fontsize=19,
                    weight="semibold",
                )
                axes[i].text(column + 0.5, row + 0.66, share, ha="center", color=text_color)

        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("")
        axes[i].set_title(model_names[i])

    axes[0].set_ylabel("Actual")
    add_heading(figure, "Confusion matrices on the test set (threshold 0.5)")
    figure.tight_layout()
    return save_figure(figure, "confusion_matrices.png")


# Compare all the models, with one box of bars for each score
def plot_metric_comparison(comparison_table):
    metrics = ["F1", "ROC-AUC", "Precision", "Recall"]
    questions = [
        "Overall balance",
        "Puts buyers above non-buyers",
        "Flagged sessions that bought",
        "Buyers that were found",
    ]

    # barh draws from the bottom up, so the best F1 goes last to be at the top
    table = comparison_table.sort_values("F1")
    figure, axes = plt.subplots(1, 4, figsize=(17, 5.2), sharey=True)

    for i in range(4):
        scores = table[metrics[i]]
        for j in range(len(table)):
            model_name = table["Model"].iloc[j]
            score = scores.iloc[j]

            # A light bar shows how far the score is from a perfect 1.0
            axes[i].barh(model_name, 1, color=GRID_COLOR, height=0.5)
            axes[i].barh(model_name, score, color=MODEL_COLORS[model_name], height=0.5)

            # The best score of each box is bold
            weight = "normal"
            if score == scores.max():
                weight = "bold"
            axes[i].text(1.04, j, f"{score:.2f}", va="center", fontsize=14, fontweight=weight)

        axes[i].set_title(metrics[i] + "\n", fontsize=16)
        axes[i].text(0, 1.03, questions[i], transform=axes[i].transAxes, color=SOFT_TEXT_COLOR)
        axes[i].set_xlim(0, 1.2)
        axes[i].set_xticks([])
        axes[i].grid(False)
        axes[i].spines[["left", "bottom"]].set_visible(False)
        axes[i].tick_params(axis="y", labelsize=13, labelcolor=TEXT_COLOR)

    add_heading(figure, "Which model is best? Scores on the test set (threshold 0.5)")
    figure.tight_layout()
    return save_figure(figure, "metric_comparison.png")


# Score the models on smaller groups, for example only new visitors or only November
def evaluate_slices(models, model_names, test_features, test_target):
    rows = []
    for model_name in model_names:
        probabilities = get_purchase_probabilities(models[model_name], test_features)
        predictions = (probabilities >= 0.5).astype(int)

        for column in ["VisitorType", "Month", "Region"]:
            for value in sorted(test_features[column].unique()):
                # Pick only the sessions that belong to this group
                in_group = (test_features[column] == value).to_numpy()
                group_target = test_target[in_group]
                group_predictions = predictions[in_group]
                rows.append(
                    {
                        "Model": model_name,
                        "Slice": column,
                        "Value": str(value),
                        "Sessions": len(group_target),
                        "Buyers": group_target.sum(),
                        "Purchase rate": group_target.mean(),
                        "Precision": precision_score(group_target, group_predictions, zero_division=0),
                        "Recall": recall_score(group_target, group_predictions, zero_division=0),
                        "F1": f1_score(group_target, group_predictions, zero_division=0),
                    }
                )

    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUTPUTS_FOLDER + "/slice_analysis.csv", index=False)
    plot_slice_scores(table, model_names)
    return table


# Bar charts of F1 for each visitor type and each month
def plot_slice_scores(slice_table, model_names):
    figure, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 3]})
    columns = ["VisitorType", "Month"]
    bar_width = 0.8 / len(model_names)

    for i in range(2):
        rows = slice_table[slice_table["Slice"] == columns[i]]

        # Show the months in calendar order
        values = list(rows["Value"].unique())
        if columns[i] == "Month":
            values = MONTH_ORDER

        for j in range(len(model_names)):
            model_rows = rows[rows["Model"] == model_names[j]].set_index("Value").loc[values]
            positions = []
            for k in range(len(values)):
                positions.append(k + j * bar_width)
            axes[i].bar(
                positions,
                model_rows["F1"],
                width=bar_width - 0.03,
                color=MODEL_COLORS[model_names[j]],
                label=model_names[j],
            )

        # Show how many buyers each group has, because small groups give unreliable scores
        ticks = []
        labels = []
        for k in range(len(values)):
            ticks.append(k + bar_width * (len(model_names) - 1) / 2)
            labels.append(f"{values[k]}\n({model_rows['Buyers'].iloc[k]} buyers)")
        axes[i].set_xticks(ticks, labels, fontsize=8)
        axes[i].set_ylim(0, 1)
        axes[i].set_title("F1 by " + columns[i])

    axes[0].set_ylabel("F1 (test set, threshold 0.5)")
    axes[1].legend(ncols=2, loc="upper right", bbox_to_anchor=(1, 1.13))
    figure.tight_layout()
    return save_figure(figure, "slice_scores.png")
