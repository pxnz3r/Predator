# Checks if the probabilities can be trusted, and corrects them.
# If a model says 0.30, then about 30% of those sessions should really buy.

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

from predator.data import save_figure
from predator.evaluate import OUTPUTS_FOLDER, get_purchase_probabilities
from predator.models import MODEL_COLORS, MODEL_LINES
from predator.style import SOFT_TEXT_COLOR
from predator.threshold import break_even_probability, calculate_profit
from predator.train import make_folds


# Train a copy of the model that also learns to correct its probabilities
def calibrate_model(pipeline, train_features, train_target):
    calibrated = CalibratedClassifierCV(clone(pipeline), method="isotonic", cv=make_folds())
    calibrated.fit(train_features, train_target)
    return calibrated


# Start an empty plot with the diagonal line that a perfect model would follow
def start_reliability_plot(title):
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], color=SOFT_TEXT_COLOR, linewidth=0.8, label="Perfectly calibrated")
    axis.set_xlabel("Predicted purchase probability")
    axis.set_ylabel("Real purchase rate in the bin")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(title, fontsize=12)
    return figure, axis


# Add the line of one model to the plot
def draw_reliability_line(axis, name, probabilities, test_target, color, line_style):
    # Put the sessions in 10 equal groups and compare the prediction with the real rate
    real_rate, predicted = calibration_curve(test_target, probabilities, n_bins=10, strategy="quantile")
    brier = brier_score_loss(test_target, probabilities)
    label = f"{name} (Brier {brier:.3f})"
    axis.plot(predicted, real_rate, marker="o", color=color, linestyle=line_style, label=label)


# Add the legend and save the plot
def finish_reliability_plot(figure, axis, filename):
    axis.legend(fontsize=8, loc="upper left")
    figure.tight_layout()
    return save_figure(figure, filename)


# Check every model, then correct the chosen models and compare before and after
def run_calibration_analysis(
    models, model_names_to_calibrate, train_features, train_target, test_features, test_target
):
    print("Checking the probabilities...")
    cutoff = break_even_probability()
    rows = []

    all_figure, all_axis = start_reliability_plot("Reliability diagram (test set)")
    change_figure, change_axis = start_reliability_plot("Before and after isotonic calibration (test set)")

    for model_name in models:
        color = MODEL_COLORS[model_name]
        raw = get_purchase_probabilities(models[model_name], test_features)
        draw_reliability_line(all_axis, model_name, raw, test_target, color, MODEL_LINES[model_name])

        # The Brier score is the average squared error of the probabilities, lower is better
        row = {
            "Model": model_name,
            "Brier (raw)": brier_score_loss(test_target, raw),
            "ROC-AUC (raw)": roc_auc_score(test_target, raw),
            "Mean probability (raw)": raw.mean(),
            "Profit at break-even (raw)": calculate_profit(test_target, raw, cutoff)["profit"],
        }

        if model_name in model_names_to_calibrate:
            calibrated_model = calibrate_model(models[model_name], train_features, train_target)
            fixed = get_purchase_probabilities(calibrated_model, test_features)
            row["Brier (calibrated)"] = brier_score_loss(test_target, fixed)
            row["ROC-AUC (calibrated)"] = roc_auc_score(test_target, fixed)
            row["Mean probability (calibrated)"] = fixed.mean()
            row["Profit at break-even (calibrated)"] = calculate_profit(test_target, fixed, cutoff)["profit"]
            draw_reliability_line(change_axis, model_name + " raw", raw, test_target, color, ":")
            draw_reliability_line(change_axis, model_name + " calibrated", fixed, test_target, color, "-")

        rows.append(row)

    finish_reliability_plot(all_figure, all_axis, "calibration_all_models.png")
    finish_reliability_plot(change_figure, change_axis, "calibration_before_after.png")

    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUTPUTS_FOLDER + "/calibration_summary.csv", index=False)
    return table
