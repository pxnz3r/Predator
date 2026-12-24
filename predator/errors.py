# Looks at the sessions the best model gets wrong and what they have in common.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from predator.data import MONTH_ORDER, NUMERICAL_FEATURES, save_figure
from predator.evaluate import OUTPUTS_FOLDER, get_purchase_probabilities
from predator.style import (
    BLUE,
    GREEN,
    NO_PURCHASE_COLOR,
    PINK,
    PLUM,
    PURCHASE_COLOR,
    PURPLE,
    RED,
    TEXT_COLOR,
    add_heading,
)

# The four possible results of a prediction
CAUGHT_BUYER = "Caught buyer (TP)"
MISSED_BUYER = "Missed buyer (FN)"
FALSE_ALARM = "False alarm (FP)"
CORRECT_NON_BUYER = "Correct non-buyer (TN)"
GROUP_ORDER = [CAUGHT_BUYER, MISSED_BUYER, FALSE_ALARM, CORRECT_NON_BUYER]
GROUP_COLORS = [RED, PURPLE, BLUE, NO_PURCHASE_COLOR]


# Put every test session in one of the four groups
def label_prediction_groups(pipeline, test_features, test_target, threshold):
    sessions = test_features.copy()
    sessions["actual"] = test_target
    sessions["probability"] = get_purchase_probabilities(pipeline, test_features)
    sessions["predicted"] = (sessions["probability"] >= threshold).astype(int)

    bought = sessions["actual"] == 1
    flagged = sessions["predicted"] == 1
    sessions["group"] = CORRECT_NON_BUYER
    sessions.loc[bought & flagged, "group"] = CAUGHT_BUYER
    sessions.loc[bought & ~flagged, "group"] = MISSED_BUYER
    sessions.loc[~bought & flagged, "group"] = FALSE_ALARM
    return sessions


# Average of every numerical feature in each group
def summarise_numerical_features(sessions):
    groups = sessions.groupby("group")
    summary = groups[NUMERICAL_FEATURES + ["probability"]].mean()
    summary["sessions"] = groups.size()

    # The average of True/False values is the share that is True
    has_zero = sessions["PageValues"] == 0
    summary["share with PageValues = 0"] = has_zero.groupby(sessions["group"]).mean()
    summary["median ProductRelated_Duration"] = groups["ProductRelated_Duration"].median()

    summary = summary.loc[GROUP_ORDER].round(3)
    summary.to_csv(OUTPUTS_FOLDER + "/error_numerical_summary.csv", index_label="group")
    return summary


# Share of each category inside each group, every row adds up to 1
def summarise_categorical_feature(sessions, column):
    shares = pd.crosstab(sessions["group"], sessions[column], normalize="index")
    shares = shares.loc[GROUP_ORDER]
    if column == "Month":
        shares = shares[MONTH_ORDER]
    return shares.round(3)


# Four plots that compare the groups
def plot_error_analysis(sessions, model_name):
    figure, axes = plt.subplots(2, 2, figsize=(16, 11))
    labels = ["Caught buyer\n(TP)", "Missed buyer\n(FN)", "False alarm\n(FP)", "Correct non-buyer\n(TN)"]

    # Top row: box plots of two numerical features
    columns = ["PageValues", "ProductRelated_Duration"]
    for i in range(2):
        # The log makes very small and very big values fit in one plot
        values = []
        for group in GROUP_ORDER:
            values.append(np.log1p(sessions[sessions["group"] == group][columns[i]]))

        boxes = axes[0][i].boxplot(values, patch_artist=True, showfliers=False, widths=0.5)
        for j in range(4):
            boxes["boxes"][j].set_facecolor(GROUP_COLORS[j])
            boxes["boxes"][j].set_edgecolor(TEXT_COLOR)
            boxes["medians"][j].set_color(TEXT_COLOR)
        axes[0][i].set_xticks([1, 2, 3, 4], labels)
        axes[0][i].set_title(columns[i] + " by outcome group")
        axes[0][i].set_ylabel("log(1 + " + columns[i] + ")")

    # Bottom left: visitor types in each group
    visitor_shares = summarise_categorical_feature(sessions, "VisitorType")
    visitor_shares.plot(kind="bar", ax=axes[1][0], color=[PINK, GREEN, PLUM], rot=0)
    axes[1][0].set_xticklabels(labels)
    axes[1][0].set_title("Visitor type within each group")
    axes[1][0].set_ylabel("Share of the group")
    axes[1][0].set_xlabel("")
    axes[1][0].set_ylim(0, 1.15)
    axes[1][0].legend(ncols=3, loc="upper left")

    # Bottom right: months in each group, without the correct non-buyers
    month_shares = summarise_categorical_feature(sessions, "Month")
    for i in range(3):
        axes[1][1].plot(
            MONTH_ORDER,
            month_shares.loc[GROUP_ORDER[i]],
            marker="o",
            color=GROUP_COLORS[i],
            linewidth=2,
            label=GROUP_ORDER[i],
        )
    axes[1][1].set_title("Month within each group")
    axes[1][1].set_ylabel("Share of the group")
    axes[1][1].legend()

    add_heading(figure, "Error analysis of " + model_name + " on the test set")
    figure.tight_layout()
    return save_figure(figure, "error_analysis.png")


# Histogram of the probabilities for real buyers and non-buyers
def plot_probability_histogram(sessions, threshold, model_name):
    non_buyers = sessions[sessions["actual"] == 0]["probability"]
    buyers = sessions[sessions["actual"] == 1]["probability"]
    bins = np.linspace(0, 1, 41)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(non_buyers, bins=bins, color=NO_PURCHASE_COLOR, label="Did not buy")
    axis.hist(buyers, bins=bins, alpha=0.75, color=PURCHASE_COLOR, label="Bought")
    axis.axvline(threshold, color=TEXT_COLOR, linestyle="--", label=f"Threshold {threshold:.2f}")
    axis.set_yscale("log")
    axis.set_xlabel("Predicted purchase probability")
    axis.set_ylabel("Number of sessions (log scale)")
    axis.set_title("Predicted probabilities of " + model_name)
    axis.legend()
    return save_figure(figure, "error_probability_histogram.png")


# Write the findings as text, using the numbers from this run
def write_error_findings(sessions, summary, model_name, threshold):
    visitors = summarise_categorical_feature(sessions, "VisitorType")
    months = summarise_categorical_feature(sessions, "Month")
    caught = summary.loc[CAUGHT_BUYER]
    missed = summary.loc[MISSED_BUYER]
    false_alarm = summary.loc[FALSE_ALARM]

    # Find the month that is more common in the mistakes than in the caught buyers
    missed_month = (months.loc[MISSED_BUYER] - months.loc[CAUGHT_BUYER]).idxmax()
    alarm_month = (months.loc[FALSE_ALARM] - months.loc[CAUGHT_BUYER]).idxmax()

    missed_new = visitors.loc[MISSED_BUYER, "New_Visitor"]
    caught_new = visitors.loc[CAUGHT_BUYER, "New_Visitor"]
    if abs(missed_new - caught_new) < 0.05:
        visitor_text = (
            f"**Visitor type is not the reason.** {missed_new:.0%} of missed buyers are new visitors, "
            f"about the same as caught buyers ({caught_new:.0%})."
        )
    else:
        visitor_text = (
            f"**Visitor type.** {missed_new:.0%} of missed buyers are new visitors, "
            f"against {caught_new:.0%} of caught buyers."
        )

    text = f"""# Error analysis: {model_name} (threshold {threshold:.2f})

| Group | Sessions | Mean PageValues | Share with PageValues = 0 | Median product time (s) | Mean ExitRates | Mean probability |
|---|---|---|---|---|---|---|
"""
    for group in GROUP_ORDER:
        row = summary.loc[group]
        text = text + f"| {group} | {row['sessions']:.0f} | {row['PageValues']:.1f} "
        text = text + f"| {row['share with PageValues = 0']:.0%} "
        text = text + f"| {row['median ProductRelated_Duration']:.0f} "
        text = text + f"| {row['ExitRates']:.3f} | {row['probability']:.2f} |\n"

    text = (
        text
        + f"""
## What the missed buyers have in common

- **They look like browsers, not buyers.** {missed["share with PageValues = 0"]:.0%} of missed buyers have PageValues = 0, against {caught["share with PageValues = 0"]:.0%} of caught buyers. PageValues is the model's strongest signal, so a buyer who never passed through a page linked to earlier purchases gets a low probability (mean {missed["probability"]:.2f}).
- **Less engagement.** Their median time on product pages is {missed["median ProductRelated_Duration"]:.0f} s, against {caught["median ProductRelated_Duration"]:.0f} s for caught buyers, and their mean exit rate is higher ({missed["ExitRates"]:.3f} vs {caught["ExitRates"]:.3f}).
- {visitor_text}
- **Timing.** {missed_month} is over-represented: {months.loc[MISSED_BUYER, missed_month]:.0%} of missed buyers against {months.loc[CAUGHT_BUYER, missed_month]:.0%} of caught buyers.

## What the false alarms have in common

- They look like buyers: mean PageValues {false_alarm["PageValues"]:.1f} (caught buyers: {caught["PageValues"]:.1f}) and only {false_alarm["share with PageValues = 0"]:.0%} have PageValues = 0. They reached valuable pages and then left without paying, which the features cannot tell apart from a purchase.
- {visitors.loc[FALSE_ALARM, "Returning_Visitor"]:.0%} of false alarms are returning visitors, against {visitors.loc[CAUGHT_BUYER, "Returning_Visitor"]:.0%} of caught buyers: people who come back, browse valuable pages and still do not buy.
- {alarm_month} is over-represented: {months.loc[FALSE_ALARM, alarm_month]:.0%} of false alarms against {months.loc[CAUGHT_BUYER, alarm_month]:.0%} of caught buyers.

## Why the model struggles

The dataset records how a session behaved, not why. A buyer who already knew what to buy can arrive, buy quickly and leave, without the page-value trail that most buyers leave. And a visitor who filled a cart and abandoned it leaves exactly that trail. With PageValues as the dominant feature, the model's mistakes are mostly the sessions where PageValues points the wrong way. More data about the visitor (past orders, cart contents) would be needed to fix them; tuning the model further cannot.
"""
    )

    with open(OUTPUTS_FOLDER + "/error_analysis.md", "w") as file:
        file.write(text)
    return text


# Run the whole error analysis
def run_error_analysis(pipeline, model_name, test_features, test_target, threshold):
    print("Looking at the mistakes of", model_name)
    sessions = label_prediction_groups(pipeline, test_features, test_target, threshold)
    summary = summarise_numerical_features(sessions)

    # Put the shares of all the categories in one table
    tables = []
    for column in ["VisitorType", "Month", "Weekend"]:
        shares = summarise_categorical_feature(sessions, column)
        shares.columns = column + " = " + shares.columns.astype(str)
        tables.append(shares)
    all_shares = pd.concat(tables, axis=1)
    all_shares.to_csv(OUTPUTS_FOLDER + "/error_categorical_summary.csv", index_label="group")

    plot_error_analysis(sessions, model_name)
    plot_probability_histogram(sessions, threshold, model_name)
    write_error_findings(sessions, summary, model_name, threshold)
    return sessions
