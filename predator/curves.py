# Learning and validation curves, used to check for overfitting and underfitting.

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import learning_curve, validation_curve

from predator.data import save_figure
from predator.evaluate import OUTPUTS_FOLDER
from predator.models import DECISION_TREE, KNN, MODEL_COLORS
from predator.style import TEXT_COLOR, add_heading
from predator.train import make_folds

TREE_DEPTHS_TO_TRY = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]
NEIGHBOURS_TO_TRY = [1, 3, 5, 9, 15, 21, 31, 51, 75, 101]


# Draw the average score of the 5 folds, with a light band that shows how much they differ
def draw_score_line(axis, x_values, scores, color, line_style, label):
    average = scores.mean(axis=1)
    spread = scores.std(axis=1)
    axis.plot(x_values, average, color=color, linestyle=line_style, marker="o", label=label)
    axis.fill_between(x_values, average - spread, average + spread, color=color, alpha=0.15)


# Show how the score changes when the model gets more training data
def plot_learning_curves(models, train_features, train_target):
    print("Drawing the learning curves...")
    model_names = [DECISION_TREE, KNN]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    rows = []

    for i in range(2):
        model_name = model_names[i]
        sizes, train_scores, cv_scores = learning_curve(
            models[model_name],
            train_features,
            train_target,
            train_sizes=[0.1, 0.28, 0.46, 0.64, 0.82, 1.0],
            cv=make_folds(),
            scoring="f1",
            n_jobs=-1,
        )

        # A big gap between the two lines means overfitting
        color = MODEL_COLORS[model_name]
        draw_score_line(axes[i], sizes, train_scores, color, "--", "Training F1")
        draw_score_line(axes[i], sizes, cv_scores, color, "-", "Cross-validated F1")
        axes[i].set_title(model_name, fontsize=11)
        axes[i].set_xlabel("Number of training sessions")
        axes[i].legend(fontsize=9, loc="lower right")

        for j in range(len(sizes)):
            rows.append(
                {
                    "Model": model_name,
                    "Training sessions": sizes[j],
                    "Training F1": train_scores[j].mean(),
                    "CV F1": cv_scores[j].mean(),
                }
            )

    axes[0].set_ylabel("F1")
    axes[0].set_ylim(0, 1.05)
    add_heading(figure, "Learning curves: does more data help?")
    figure.tight_layout()
    save_figure(figure, "learning_curves.png")

    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUTPUTS_FOLDER + "/learning_curves.csv", index=False)
    return table


# Show how the score changes when we change one setting of the model
def plot_validation_curves(models, train_features, train_target):
    print("Drawing the validation curves...")
    model_names = [DECISION_TREE, KNN]
    parameters = ["model__max_depth", "model__n_neighbors"]
    parameter_values = [TREE_DEPTHS_TO_TRY, NEIGHBOURS_TO_TRY]
    axis_labels = ["max_depth", "n_neighbors (k)"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    rows = []

    for i in range(2):
        model = models[model_names[i]]
        values = parameter_values[i]
        train_scores, cv_scores = validation_curve(
            model,
            train_features,
            train_target,
            param_name=parameters[i],
            param_range=values,
            cv=make_folds(),
            scoring="f1",
            n_jobs=-1,
        )

        color = MODEL_COLORS[model_names[i]]
        draw_score_line(axes[i], values, train_scores, color, "--", "Training F1")
        draw_score_line(axes[i], values, cv_scores, color, "-", "Cross-validated F1")

        # Mark the value that grid search picked
        tuned_value = model.get_params()[parameters[i]]
        axes[i].axvline(tuned_value, color=TEXT_COLOR, linestyle=":", label=f"Tuned value ({tuned_value})")
        axes[i].set_title(model_names[i], fontsize=11)
        axes[i].set_xlabel(axis_labels[i])
        axes[i].legend(fontsize=9, loc="lower right")

        for j in range(len(values)):
            rows.append(
                {
                    "Model": model_names[i],
                    "Setting": axis_labels[i],
                    "Value": values[j],
                    "Training F1": train_scores[j].mean(),
                    "CV F1": cv_scores[j].mean(),
                }
            )

    axes[0].set_ylabel("F1")
    axes[0].set_ylim(0, 1.05)
    add_heading(figure, "Validation curves: from underfitting to overfitting")
    figure.tight_layout()
    save_figure(figure, "validation_curves.png")

    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUTPUTS_FOLDER + "/validation_curves.csv", index=False)
    return table
