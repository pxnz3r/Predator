# Picks the probability cutoff that earns the shop the most profit.
# The shop sends a discount offer to every session at or above the cutoff.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score, precision_score, recall_score

from predator.data import save_figure
from predator.evaluate import OUTPUTS_FOLDER, get_purchase_probabilities
from predator.models import MODEL_COLORS
from predator.style import BACKGROUND_COLOR, RED_MAP, SOFT_TEXT_COLOR, add_heading

# These three numbers are our own assumptions, they are not in the dataset
# Profit from one order, in dollars
AVERAGE_ORDER_PROFIT = 60.0
# Cost of sending one offer, in dollars
OFFER_COST = 6.0
# Share of the order profit that we get because of the offer
OFFER_CONVERSION_BOOST = 0.40

# All cutoffs from 0.01 to 0.99
THRESHOLDS_TO_TRY = np.arange(1, 100) / 100

# Other values to try, to see how much our assumptions matter
OFFER_COSTS_TO_TRY = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
CONVERSION_BOOSTS_TO_TRY = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]


# Profit from one buyer who gets the offer (tp) and one non-buyer who gets it (fp)
def profit_per_outcome(
    order_profit=AVERAGE_ORDER_PROFIT, offer_cost=OFFER_COST, conversion_boost=OFFER_CONVERSION_BOOST
):
    return {"tp": order_profit * conversion_boost - offer_cost, "fp": -offer_cost}


# Total profit if we send the offer to every session at or above the threshold
def calculate_profit(
    true_target,
    probabilities,
    threshold,
    order_profit=AVERAGE_ORDER_PROFIT,
    offer_cost=OFFER_COST,
    conversion_boost=OFFER_CONVERSION_BOOST,
):
    bought = np.array(true_target) == 1
    gets_offer = np.array(probabilities) >= threshold

    # Count the four possible outcomes
    tp = int((gets_offer & bought).sum())
    fp = int((gets_offer & ~bought).sum())
    fn = int((~gets_offer & bought).sum())
    tn = int((~gets_offer & ~bought).sum())

    # Sessions without an offer cost nothing and earn nothing extra
    values = profit_per_outcome(order_profit, offer_cost, conversion_boost)
    profit = tp * values["tp"] + fp * values["fp"]
    return {"profit": float(profit), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "targeted": tp + fp}


# Calculate the profit and the scores at every threshold
def build_threshold_curve(true_target, probabilities):
    rows = []
    for threshold in THRESHOLDS_TO_TRY:
        predictions = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "threshold": threshold,
                "profit": calculate_profit(true_target, probabilities, threshold)["profit"],
                "precision": precision_score(true_target, predictions, zero_division=0),
                "recall": recall_score(true_target, predictions, zero_division=0),
                "f1": f1_score(true_target, predictions, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


# Find the threshold with the best F1 and the one with the best profit
def find_best_thresholds(curve):
    best_f1_row = curve["f1"].idxmax()
    best_profit_row = curve["profit"].idxmax()
    return float(curve["threshold"][best_f1_row]), float(curve["threshold"][best_profit_row])


# Pick the thresholds for every model and compare them on the test data
def tune_thresholds(models, training_results, train_target, test_features, test_target):
    rows = []
    chosen_thresholds = {}
    training_curves = {}

    for model_name in models:
        # The thresholds are picked on training data, so the test data stays unseen
        curve = build_threshold_curve(train_target, training_results[model_name]["oof_probabilities"])
        best_f1, best_profit = find_best_thresholds(curve)
        training_curves[model_name] = curve
        chosen_thresholds[model_name] = {"default": 0.5, "best_f1": best_f1, "best_profit": best_profit}

        probabilities = get_purchase_probabilities(models[model_name], test_features)
        options = {"Default 0.5": 0.5, "Best F1": best_f1, "Best profit": best_profit}
        for option in options:
            threshold = options[option]
            predictions = (probabilities >= threshold).astype(int)
            result = calculate_profit(test_target, probabilities, threshold)
            rows.append(
                {
                    "Model": model_name,
                    "Threshold type": option,
                    "Threshold": threshold,
                    "Precision": precision_score(test_target, predictions, zero_division=0),
                    "Recall": recall_score(test_target, predictions, zero_division=0),
                    "F1": f1_score(test_target, predictions, zero_division=0),
                    "Sessions targeted": result["targeted"],
                    "Profit ($)": result["profit"],
                }
            )

    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUTPUTS_FOLDER + "/threshold_comparison.csv", index=False)
    return table, chosen_thresholds, training_curves


# Plot the profit (top row) and F1 (bottom row) at every threshold, one column per model
def plot_profit_curves(training_curves, chosen_thresholds):
    model_names = list(training_curves)
    figure, axes = plt.subplots(
        2, len(model_names), figsize=(4.4 * len(model_names), 7), sharex=True, sharey="row"
    )

    for i in range(len(model_names)):
        curve = training_curves[model_names[i]]
        color = MODEL_COLORS[model_names[i]]
        best_profit = chosen_thresholds[model_names[i]]["best_profit"]
        best_f1 = chosen_thresholds[model_names[i]]["best_f1"]

        # Mark the best threshold with a dot and write its value in the title
        axes[0][i].plot(curve["threshold"], curve["profit"], color=color)
        axes[0][i].plot(best_profit, curve["profit"].max(), "o", color=color, markersize=10)
        axes[0][i].axhline(0, color=SOFT_TEXT_COLOR, linewidth=0.8)
        axes[0][i].set_title(f"{model_names[i]}\nBest profit at {best_profit:.2f}")

        axes[1][i].plot(curve["threshold"], curve["f1"], color=color)
        axes[1][i].plot(best_f1, curve["f1"].max(), "o", color=color, markersize=10)
        axes[1][i].set_title(f"Best F1 at {best_f1:.2f}")
        axes[1][i].set_xlabel("Threshold")
        axes[1][i].set_ylim(0, 0.8)

    axes[0][0].set_ylabel("Profit on training data ($)")
    axes[1][0].set_ylabel("F1 on training data")
    add_heading(figure, "Which threshold earns the most?")
    figure.tight_layout()
    return save_figure(figure, "profit_vs_threshold.png")


# The probability where the expected profit of an offer is exactly zero
def break_even_probability(
    order_profit=AVERAGE_ORDER_PROFIT, offer_cost=OFFER_COST, conversion_boost=OFFER_CONVERSION_BOOST
):
    return offer_cost / (order_profit * conversion_boost)


# Find the most profitable threshold for any order profit, offer cost and boost
def find_best_profit_threshold(true_target, probabilities, order_profit, offer_cost, conversion_boost):
    # Start with "send no offers", which has a threshold of 1 and no profit
    best_threshold = 1.0
    best_profit = 0.0
    for threshold in THRESHOLDS_TO_TRY:
        result = calculate_profit(
            true_target, probabilities, threshold, order_profit, offer_cost, conversion_boost
        )
        if result["profit"] > best_profit:
            best_threshold = float(threshold)
            best_profit = result["profit"]
    return best_threshold, best_profit


# Find the best threshold again for other offer costs and boosts
def run_sensitivity_analysis(training_results, train_target, model_names):
    print("Trying other business assumptions...")
    rows = []
    for model_name in model_names:
        probabilities = training_results[model_name]["oof_probabilities"]
        for cost in OFFER_COSTS_TO_TRY:
            for boost in CONVERSION_BOOSTS_TO_TRY:
                best_threshold, best_profit = find_best_profit_threshold(
                    train_target, probabilities, AVERAGE_ORDER_PROFIT, cost, boost
                )
                break_even = break_even_probability(AVERAGE_ORDER_PROFIT, cost, boost)
                rows.append(
                    {
                        "Model": model_name,
                        "Offer cost": cost,
                        "Conversion boost": boost,
                        "Break-even probability": round(break_even, 3),
                        "Best threshold": best_threshold,
                        "Training profit": round(best_profit, 2),
                    }
                )

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS_FOLDER + "/sensitivity_analysis.csv", index=False)
    plot_sensitivity_heatmaps(table, model_names)
    return table


# Heatmap of the best threshold for every offer cost and boost
def plot_sensitivity_heatmaps(sensitivity_table, model_names):
    figure, axes = plt.subplots(1, len(model_names), figsize=(6.2 * len(model_names), 5))

    for i in range(len(model_names)):
        rows = sensitivity_table[sensitivity_table["Model"] == model_names[i]]
        grid = rows.pivot(index="Offer cost", columns="Conversion boost", values="Best threshold")
        sns.heatmap(
            grid,
            annot=True,
            fmt=".2f",
            cmap=RED_MAP,
            vmin=0,
            vmax=1,
            linewidths=2,
            linecolor=BACKGROUND_COLOR,
            cbar=False,
            ax=axes[i],
        )
        axes[i].set_title(model_names[i])
        axes[i].set_xlabel("Conversion boost from the offer (1.00 = send no offers)")
        axes[i].set_ylabel("Offer cost ($)")

    add_heading(
        figure, f"Best threshold for other business assumptions (order profit ${AVERAGE_ORDER_PROFIT:.0f})"
    )
    figure.tight_layout()
    return save_figure(figure, "sensitivity_thresholds.png")
