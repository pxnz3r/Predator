# The colors and the look of all the charts.

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Save plots as image files without opening a window
matplotlib.use("Agg")

# Red is the main color, the others help to tell things apart
RED = "#D7193F"
PURPLE = "#6433AC"
BLUE = "#4A8FE7"
PINK = "#F08DB8"
GREEN = "#1FA574"
PLUM = "#4A1247"

# Colors for the text, the grid lines and the background
TEXT_COLOR = "#2B1020"
SOFT_TEXT_COLOR = "#75606C"
GRID_COLOR = "#F0E2E6"
BACKGROUND_COLOR = "#FFFAFA"

# Buyers are red and non-buyers are light purple in every chart
PURCHASE_COLOR = RED
NO_PURCHASE_COLOR = "#C9B8E0"

# Heatmap colors, a higher number is a stronger red and then purple
RED_MAP = LinearSegmentedColormap.from_list("red_map", ["#FFF1F3", "#F9A8BC", RED, PLUM])

# Correlations: blue is negative, white is zero and red is positive
CORRELATION_MAP = LinearSegmentedColormap.from_list("correlation_map", [BLUE, "#FFFAFA", RED])


# Set the fonts, colors and lines that every chart uses
def set_chart_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["font.size"] = 11
    plt.rcParams["text.color"] = TEXT_COLOR

    plt.rcParams["figure.facecolor"] = BACKGROUND_COLOR
    plt.rcParams["axes.facecolor"] = BACKGROUND_COLOR
    plt.rcParams["axes.edgecolor"] = GRID_COLOR
    plt.rcParams["axes.labelcolor"] = SOFT_TEXT_COLOR
    plt.rcParams["xtick.color"] = SOFT_TEXT_COLOR
    plt.rcParams["ytick.color"] = SOFT_TEXT_COLOR
    plt.rcParams["xtick.major.size"] = 0
    plt.rcParams["ytick.major.size"] = 0

    # Titles are on the left, and the top and right borders are removed
    plt.rcParams["axes.titlelocation"] = "left"
    plt.rcParams["axes.titleweight"] = "semibold"
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.titlepad"] = 12
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # Light grid lines behind the data
    plt.rcParams["axes.grid"] = True
    plt.rcParams["axes.grid.axis"] = "y"
    plt.rcParams["axes.axisbelow"] = True
    plt.rcParams["grid.color"] = GRID_COLOR
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["lines.linewidth"] = 2.2


# Write the main title of a figure in the top left corner
def add_heading(figure, text):
    figure.suptitle(text, x=0.01, ha="left", fontsize=17, fontweight="semibold")


set_chart_style()
