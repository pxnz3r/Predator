# Loads the dataset, checks it, draws the first plots and splits it.

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

from predator.style import CORRELATION_MAP, NO_PURCHASE_COLOR, PURCHASE_COLOR, TEXT_COLOR, add_heading

DATASET_FILENAME = "online_shoppers_intention.csv"
FIGURES_FOLDER = "outputs/figures"

# Using the same random state gives the same results on every run
RANDOM_STATE = 42

# The column we want to predict: 1 = purchase, 0 = no purchase
TARGET_COLUMN = "Revenue"

NUMERICAL_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

# Some of these hold numbers, but the numbers are only codes (browser 2 is not twice browser 1)
CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# Find the CSV file in the data folder, or in the Kaggle input folder
def find_dataset():
    local_path = "data/" + DATASET_FILENAME
    if os.path.isfile(local_path):
        return local_path

    for folder, _, files in os.walk("/kaggle/input"):
        if DATASET_FILENAME in files:
            return folder + "/" + DATASET_FILENAME

    return None


# Read the CSV file into a DataFrame
def load_dataset(path=None):
    if path is None:
        path = find_dataset()

    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(
            "Dataset not found. Download " + DATASET_FILENAME + " from "
            "https://archive.ics.uci.edu/dataset/468 and put it in the data folder."
        )

    print("Loading dataset from:", path)
    data = pd.read_csv(path)

    # Change the target from True/False to 1/0
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)
    return data


# Print basic information about the data and look for problems
def validate_dataset(data):
    for column in ALL_FEATURES + [TARGET_COLUMN]:
        if column not in data.columns:
            raise ValueError("The dataset is missing this column: " + column)

    print("Shape:", data.shape)
    data.info()
    print(data.describe())

    # Count the missing values, repeated rows and negative numbers
    missing_values = int(data.isnull().sum().sum())
    duplicate_rows = int(data.duplicated().sum())
    negative_values = int((data[NUMERICAL_FEATURES] < 0).sum().sum())
    purchase_rate = float(data[TARGET_COLUMN].mean())

    print("Missing values:", missing_values)
    print("Negative values:", negative_values)
    print("Purchase rate:", round(purchase_rate, 3))

    # Duplicates are kept because short one-page visits really do repeat
    print("Duplicate rows (kept):", duplicate_rows)

    return {
        "rows": len(data),
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "negative_values": negative_values,
        "purchase_rate": purchase_rate,
    }


# Split the data into 80% training and 20% testing
def split_data(data):
    features = data[ALL_FEATURES]
    target = data[TARGET_COLUMN]

    # stratify keeps the same share of buyers in both parts
    train_features, test_features, train_target, test_target = train_test_split(
        features, target, test_size=0.20, stratify=target, random_state=RANDOM_STATE
    )

    print("Training sessions:", len(train_features))
    print("Test sessions:", len(test_features))
    return train_features, test_features, train_target, test_target


# Save a plot in outputs/figures and close it
def save_figure(figure, filename):
    os.makedirs(FIGURES_FOLDER, exist_ok=True)
    path = FIGURES_FOLDER + "/" + filename
    figure.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.3)
    plt.close(figure)
    return path


# Bar chart of how many sessions bought and how many did not
def plot_class_balance(data):
    counts = data[TARGET_COLUMN].value_counts().sort_index()

    figure, axis = plt.subplots(figsize=(6, 4))
    sns.countplot(
        x=data[TARGET_COLUMN],
        hue=data[TARGET_COLUMN],
        palette=[NO_PURCHASE_COLOR, PURCHASE_COLOR],
        saturation=1,
        width=0.6,
        legend=False,
        ax=axis,
    )

    # Write the percentage and the count above each bar
    for i in range(2):
        share = counts[i] / len(data)
        axis.text(i, counts[i] + 900, f"{share:.1%}", ha="center", fontsize=18, fontweight="semibold")
        axis.text(i, counts[i] + 250, f"{counts[i]:,} sessions", ha="center", fontsize=10)

    axis.set_xticks([0, 1], ["No purchase", "Purchase"])
    axis.set_xlabel("")
    axis.set_ylabel("Number of sessions")
    axis.set_ylim(0, counts.max() * 1.2)
    axis.set_title("Class balance: most sessions do not buy")
    return save_figure(figure, "class_balance.png")


# Histogram of every numerical feature for buyers and non-buyers
def plot_numerical_distributions(data):
    figure, axes = plt.subplots(2, 5, figsize=(20, 7))
    axes = axes.flatten()

    for i in range(len(NUMERICAL_FEATURES)):
        column = NUMERICAL_FEATURES[i]

        # Leave out the top 1% so a few huge values do not squash the plot
        limit = data[column].quantile(0.99)
        normal_values = data[data[column] <= limit]

        sns.histplot(
            data=normal_values,
            x=column,
            hue=TARGET_COLUMN,
            bins=30,
            stat="density",
            common_norm=False,
            element="step",
            alpha=0.55,
            palette={0: NO_PURCHASE_COLOR, 1: PURCHASE_COLOR},
            ax=axes[i],
        )
        axes[i].set_title(column)
        axes[i].set_xlabel("")

        # Show words in the legend instead of 0 and 1
        legend = axes[i].get_legend()
        legend.set_title("")
        legend.texts[0].set_text("No purchase")
        legend.texts[1].set_text("Purchase")

    add_heading(figure, "Numerical features: buyers vs non-buyers (density, top 1% cut)")
    figure.tight_layout()
    return save_figure(figure, "numerical_distributions.png")


# Bar charts of the purchase rate for every category
def plot_categorical_purchase_rates(data):
    overall_rate = data[TARGET_COLUMN].mean()

    figure, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.flatten()

    for i in range(len(CATEGORICAL_FEATURES)):
        column = CATEGORICAL_FEATURES[i]

        # The average of 0s and 1s is the share of sessions that bought
        rates = data.groupby(column)[TARGET_COLUMN].mean()
        if column == "Month":
            rates = rates.reindex(MONTH_ORDER)

        # Groups that buy more often than average are red
        colors = []
        for rate in rates:
            if rate > overall_rate:
                colors.append(PURCHASE_COLOR)
            else:
                colors.append(NO_PURCHASE_COLOR)

        axes[i].bar(rates.index.astype(str), rates.values, color=colors, width=0.7)
        axes[i].axhline(overall_rate, color=TEXT_COLOR, linestyle="--", linewidth=1)
        axes[i].set_title(column)
        axes[i].set_ylabel("Purchase rate")
        axes[i].tick_params(axis="x", rotation=45)

    # There are 7 features but 8 boxes, so hide the last box
    axes[7].axis("off")
    add_heading(figure, "Purchase rate by category (red = above the overall rate, the dashed line)")
    figure.tight_layout()
    return save_figure(figure, "categorical_purchase_rates.png")


# Heatmap that shows which numerical columns move together
def plot_correlation_heatmap(data):
    correlation = data[NUMERICAL_FEATURES + [TARGET_COLUMN]].corr()

    figure, axis = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap=CORRELATION_MAP,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=2,
        linecolor="#FFFAFA",
        cbar_kws={"shrink": 0.8},
        ax=axis,
    )
    axis.set_title("Correlation between numerical features and Revenue")
    return save_figure(figure, "correlation_heatmap.png")


# Draw all the exploration plots
def run_eda(data):
    print("Drawing the exploration plots...")
    paths = [
        plot_class_balance(data),
        plot_numerical_distributions(data),
        plot_categorical_purchase_rates(data),
        plot_correlation_heatmap(data),
    ]
    return paths
