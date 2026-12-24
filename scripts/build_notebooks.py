# Builds both notebooks from the same text and code: python scripts/build_notebooks.py
# notebooks/predator_walkthrough.ipynb imports the code from the predator folder
# kaggle/predator-kaggle.ipynb has all the code inside it, because Kaggle cannot import our folder

import os

import nbformat

PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB_LINK = "https://github.com/pxnz3r/Predator"

SECTION_TITLES = [
    "Load and check the data",
    "Explore the data",
    "Split and prepare the data",
    "The models",
    "Train and tune",
    "Test the models",
    "Are the differences real?",
    "Overfitting and underfitting",
    "Which features matter?",
    "What if PageValues did not exist?",
    "Pick a cutoff that makes money",
    "Can we trust the probabilities?",
    "Where does the model go wrong?",
    "Conclusions",
]

BANNER = """<div style="background:#4A1247; color:#FFFFFF; padding:36px 40px; border-radius:10px;">
<h1 style="color:#FFFFFF; margin:0 0 10px 0; font-size:38px;">Predator</h1>
<p style="font-size:19px; line-height:1.5; margin:0; color:#FFD9E1;">Will this shopping session end in a purchase, and what gives it away?</p>
</div>

| Sessions | Features | Buyers | Models compared |
|:---:|:---:|:---:|:---:|
| **12,330** | **17** | **15.5%** | **5** |

We use the **Online Shoppers Purchasing Intention** dataset from UCI. Every row is one visit to an online shop: the pages opened, the time spent, the month, the type of visitor. The column `Revenue` says if the visit ended in a purchase.

| Model | Role in this project |
|:---|:---|
| **Decision Tree** | Main model |
| **K-Nearest Neighbours (KNN)** | Main model, trained with and without undersampling |
| **Naive Bayes** | Simple baseline |
| **XGBoost** | Benchmark beyond the course |
"""

WALKTHROUGH_NOTE = """> This notebook imports its functions from the `predator/` folder. `python main.py` runs the same steps in one go, and `streamlit run app.py` opens the demo app."""

KAGGLE_NOTE = f"""> The full project, with tests, documentation and a Streamlit demo app, is on [GitHub]({GITHUB_LINK}). All the code this notebook needs is included below."""

SETUP_CODE = """import os
import warnings

import pandas as pd
from IPython.display import Image, Markdown, display

warnings.filterwarnings("ignore")


# Show a saved plot
def show(path, width=900):
    display(Image(filename=path, width=width))


# Show a table with 3 decimals, a darker color means a higher number
def show_table(table, color_columns):
    styled = table.style.format(precision=3).hide(axis="index")
    display(styled.background_gradient(cmap="RdPu", subset=color_columns))"""

WALKTHROUGH_SETUP = """

# Work from the project folder, so the data and outputs folders are found
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")"""


# Read one file of the predator folder and leave out its "from predator" imports
def read_module(module_name):
    with open(PROJECT_FOLDER + "/predator/" + module_name + ".py") as file:
        lines = file.read().splitlines()

    kept_lines = []
    inside_import = False
    for line in lines:
        if line.startswith("from predator"):
            # An import that ends with "(" continues on the next lines
            inside_import = line.endswith("(")
        elif inside_import:
            if line == ")":
                inside_import = False
        else:
            kept_lines.append(line)
    return "\n".join(kept_lines).strip()


# Make the big heading of a section
def make_heading(number):
    title = SECTION_TITLES[number - 1]
    style = "color:#D7193F; border-bottom:2px solid #D7193F; padding-bottom:8px;"
    return f'<h2 id="section-{number}" style="{style}">{number}. {title}</h2>\n\n'


# Make the list of contents with a link to every section
def make_contents():
    text = "### Contents\n\n"
    for i in range(len(SECTION_TITLES)):
        text = text + f"{i + 1}. [{SECTION_TITLES[i]}](#section-{i + 1})\n"
    return text


# Build one notebook
def build_notebook(for_kaggle):
    cells = []

    # Add a text cell
    def add_text(text):
        cells.append(nbformat.v4.new_markdown_cell(text.strip()))

    # Add a code cell, the imports are only needed in the walkthrough
    def add_code(code, imports=""):
        if imports != "" and not for_kaggle:
            code = imports + "\n\n" + code
        cells.append(nbformat.v4.new_code_cell(code.strip()))

    # Kaggle needs the code of the module itself
    def add_module(module_name):
        if for_kaggle:
            add_text(f"The next cell is `predator/{module_name}.py` from the project.")
            cells.append(nbformat.v4.new_code_cell(read_module(module_name)))

    if for_kaggle:
        add_text(BANNER + "\n" + KAGGLE_NOTE)
        add_text(make_contents())
        add_code(SETUP_CODE)
    else:
        add_text(BANNER + "\n" + WALKTHROUGH_NOTE)
        add_text(make_contents())
        add_code(SETUP_CODE + WALKTHROUGH_SETUP)

    add_text(make_heading(1) + "First we read the CSV file and look at a few rows.")
    add_module("style")
    add_module("data")
    add_code(
        "dataset = load_dataset()\ndataset.head()",
        "from predator.data import NUMERICAL_FEATURES, load_dataset, run_eda, split_data",
    )
    add_text("Then we look for problems: empty cells, repeated rows and impossible negative numbers.")
    add_code("""print("Rows and columns:", dataset.shape)
print("Missing values:", dataset.isnull().sum().sum())
print("Repeated rows:", dataset.duplicated().sum())
print("Negative values:", (dataset[NUMERICAL_FEATURES] < 0).sum().sum())""")
    add_code("""dataset[NUMERICAL_FEATURES].describe().T.style.format(precision=2)""")
    add_text(
        """> **Takeaway:** the data is clean. The repeated rows stay in, because short one-page visits really do look the same."""
    )

    add_text(make_heading(2) + "How many sessions end in a purchase?")
    add_code("""dataset["Revenue"].value_counts(normalize=True)""")
    add_text(
        "Next: how do buyers differ from non-buyers, which groups buy more often, and which columns move together?"
    )
    add_code("""figure_paths = run_eda(dataset)
for path in figure_paths:
    show(path)""")
    add_text("""**What the plots show**

- Only about 15% of sessions buy. A model that always says "no purchase" would be 85% accurate and useless, so we look at **precision, recall, F1 and ROC-AUC**.
- **PageValues** separates the two groups best. Most non-buyers have a value of 0 and most buyers do not.
- **BounceRates** and **ExitRates** move together, and both are higher for non-buyers.
- **November** has the highest purchase rate, and new visitors buy more often than returning ones.

> **Takeaway:** the classes are imbalanced, and PageValues looks like the strongest clue.""")

    add_text(
        make_heading(3)
        + """We keep 20% of the sessions as a test set and do not touch it until the end. The split is **stratified**, so both parts have the same share of buyers.

| Columns | What we do | Why |
|:---|:---|:---|
| Categories (Month, VisitorType, Browser...) | One-hot encoding | Models need numbers, not words |
| Numbers, for KNN and Naive Bayes | Standard scaling | KNN compares distances, so a big unit like seconds would hide a small one like a rate |
| Numbers, for tree models | Nothing | A tree only asks "is it above this value?" |

All of this happens inside a scikit-learn `Pipeline`, so it only learns from training data. That prevents **data leakage**."""
    )
    add_module("preprocess")
    add_code("train_features, test_features, train_target, test_target = split_data(dataset)")

    add_text(
        make_heading(4)
        + """- **Decision Tree** asks yes/no questions. At each step it picks the question with the highest information gain (entropy).
- **KNN** finds the k most similar sessions and lets them vote. We also train it on **undersampled** data: all buyers and the same number of non-buyers.
- **Naive Bayes** uses Bayes' theorem and assumes the features do not depend on each other. That is not true here, which makes it a fair simple baseline.
- **XGBoost** builds many small trees, and each new tree fixes the mistakes of the earlier ones.

These are the settings we try for each model:"""
    )
    add_module("models")
    add_code(
        """parameter_grids = get_parameter_grids()
for model_name in parameter_grids:
    print(model_name)
    for setting in parameter_grids[model_name]:
        print("   ", setting.replace("model__", ""), "=", parameter_grids[model_name][setting])""",
        "from predator.models import DECISION_TREE, KNN_UNDERSAMPLED, XGBOOST, get_parameter_grids",
    )

    add_text(
        make_heading(5)
        + """`GridSearchCV` tries every combination with **5-fold cross-validation**: train on 4 parts, score on the 5th, repeat 5 times. The settings with the best average F1 win.

After that we get a probability for every training session from a model that never saw that session. We use those later to pick a cutoff without touching the test set."""
    )
    add_module("train")
    add_code(
        """training_results = train_all_models(train_features, train_target)

models = {}
for model_name in training_results:
    models[model_name] = training_results[model_name]["pipeline"]""",
        "from predator.train import train_all_models",
    )

    add_text(
        make_heading(6)
        + """Let us start with only the Decision Tree and score it by hand.

- **Precision:** of the sessions we flagged, how many really bought?
- **Recall:** of the real buyers, how many did we find?
- **F1:** one number that balances the two."""
    )
    add_code("""from sklearn.metrics import classification_report

predictions = models[DECISION_TREE].predict(test_features)
print(classification_report(test_target, predictions, target_names=["No purchase", "Purchase"]))""")
    add_text(
        "Now the same for every model. The best model is picked by its **cross-validated** F1, because picking by test score would be cheating."
    )
    add_module("evaluate")
    add_code(
        """comparison_table = build_comparison_table(models, training_results, test_features, test_target)
best_model_name = choose_best_model(comparison_table)
show_table(comparison_table, ["CV F1", "F1", "ROC-AUC"])""",
        """from predator.evaluate import build_comparison_table, choose_best_model, evaluate_slices
from predator.evaluate import plot_confusion_matrices, plot_metric_comparison, plot_roc_curves""",
    )
    add_code("""show(plot_roc_curves(models, test_features, test_target), width=600)
show(plot_confusion_matrices(models, test_features, test_target))
show(plot_metric_comparison(comparison_table), width=750)""")
    add_text("""- **XGBoost** and the **Decision Tree** are clearly ahead.
- **KNN** struggles, because with so many one-hot columns the "nearest" sessions are not very similar. Undersampling finds many more buyers but gives more false alarms.
- **Naive Bayes** flags almost every session as a buyer.

> **Takeaway:** one readable tree gets most of the way to the XGBoost benchmark.""")

    add_text(
        make_heading(7)
        + """The test set has only 382 buyers, so luck plays a part. We check three things:

- **Confidence intervals:** score 1,000 random copies of the test set and keep the middle 95% of the scores.
- **McNemar's test:** compare two models on the sessions where only one of them is right. A p-value below 0.05 means the difference is probably not luck.
- **Groups:** score new and returning visitors, and each month, on their own."""
    )
    add_module("significance")
    add_code(
        """pairs = [(DECISION_TREE, XGBOOST), (DECISION_TREE, KNN_UNDERSAMPLED)]
intervals_table, mcnemar_table = run_significance_analysis(
    models, comparison_table, test_features, test_target, pairs
)
show_table(intervals_table, ["F1", "ROC-AUC"])
show_table(mcnemar_table, ["p-value"])""",
        "from predator.significance import run_significance_analysis",
    )
    add_code("""slice_table = evaluate_slices(models, [DECISION_TREE, XGBOOST], test_features, test_target)
show("outputs/figures/slice_scores.png")""")
    add_text("""- The F1 ranges of the Decision Tree and XGBoost overlap, but McNemar's test still finds XGBoost **significantly better** (p = 0.004). It compares both models on the same sessions, so it notices smaller differences.
- **Returning visitors are the hard group.** The tree's F1 is 0.59 for them and 0.77 for new visitors.
- Months with only a few buyers give unreliable scores. February has just 1.

> **Takeaway:** XGBoost's lead is small but real.""")

    add_text(
        make_heading(8)
        + """A **learning curve** shows the score as the model gets more training data. A **validation curve** shows the score as we change one setting. A big gap between the training line and the cross-validated line means overfitting."""
    )
    add_module("curves")
    add_code(
        """learning_table = plot_learning_curves(models, train_features, train_target)
validation_table = plot_validation_curves(models, train_features, train_target)
show("outputs/figures/learning_curves.png")
show("outputs/figures/validation_curves.png")""",
        "from predator.curves import plot_learning_curves, plot_validation_curves",
    )
    add_text("""- The **Decision Tree** has a small gap (0.68 against 0.64), so its limits on depth and leaf size work.
- **A surprise:** a tree with one question, `PageValues > 0.05`, has the best cross-validated F1 (0.667). It gives only two different probabilities though, so it cannot rank sessions or support a cutoff. We keep the deeper tree.
- **KNN** is perfect on its training data because each session finds itself. That is overfitting. Its score still rises with more data.

> **Takeaway:** the tree is well balanced, KNN overfits.""")

    add_text(
        make_heading(9)
        + """We look at the tree's own importance scores, the top of the tree, and **permutation importance**: shuffle one column and see how much the score drops. A big drop means the model needs that column."""
    )
    add_module("explain")
    add_code(
        """tree_importance = plot_tree_feature_importance(models[DECISION_TREE])
show("outputs/figures/tree_feature_importance.png", width=650)
show(plot_top_of_tree(models[DECISION_TREE]))""",
        """from predator.explain import permutation_importance_all_models, plot_partial_dependence
from predator.explain import plot_top_of_tree, plot_tree_feature_importance
from predator.explain import run_ablation, write_tree_vs_xgboost_comparison""",
    )
    add_code("""importance_table = permutation_importance_all_models(models, test_features, test_target)
show("outputs/figures/permutation_importance.png", width=750)""")
    add_text("""The tree's first question is about **PageValues**, and shuffling that column hurts far more than any other. **Month** comes second.

**Partial dependence** shows the direction: we change one feature, keep the rest, and look at the average prediction.""")
    add_code("show(plot_partial_dependence(models, [DECISION_TREE, XGBOOST], train_features))")
    add_text(
        "The tree jumps as soon as PageValues is above zero, while XGBoost climbs more smoothly. November raises the probability and a high exit rate lowers it."
    )
    add_code("""text = write_tree_vs_xgboost_comparison(comparison_table, models, importance_table)
display(Markdown(text.replace("# ", "### ")))""")
    add_text("> **Takeaway:** PageValues decides most predictions, and Month comes second.")

    add_text(
        make_heading(10)
        + """PageValues is calculated from purchases that followed a page view. If the same visit's own purchase was counted, the column **leaks** part of the answer. The dataset does not say, so we train everything again without it and measure the difference."""
    )
    add_code("""ablation = run_ablation(
    train_features, train_target, test_features, test_target, comparison_table, importance_table
)
show_table(ablation["metrics"], ["F1 change", "ROC-AUC change"])
show("outputs/figures/ablation_scores.png")
show("outputs/figures/ablation_permutation_importance.png", width=750)""")
    add_text("""The Decision Tree, KNN and XGBoost lose about a third or more of their F1. They fall back on the month, the exit and bounce rates and the product pages.

> **Takeaway:** the scores without PageValues are the honest lower limit for a live shop.""")

    add_text(
        make_heading(11)
        + """Say the shop sends a discount offer to every session the model flags. We assume an order earns $60, an offer costs $6, and the offer secures 40% of the order profit. These numbers are our own, they are not in the dataset.

| What happens | Profit |
|:---|:---|
| Offer sent to a buyer | 60 x 0.40 - 6 = **$18** |
| Offer sent to a non-buyer | **-$6** |
| No offer sent | **$0** |

We try every cutoff from 0.01 to 0.99 on the training data, then check the chosen ones on the test set."""
    )
    add_module("threshold")
    add_code(
        """threshold_table, chosen_thresholds, training_curves = tune_thresholds(
    models, training_results, train_target, test_features, test_target
)
show(plot_profit_curves(training_curves, chosen_thresholds))
show_table(threshold_table, ["Profit ($)"])""",
        "from predator.threshold import plot_profit_curves, run_sensitivity_analysis, tune_thresholds",
    )
    add_text(
        "Our three business numbers are guesses, so we repeat the search for 36 other combinations. A cutoff of 1.00 means that no offer is worth sending."
    )
    add_code("""sensitivity_table = run_sensitivity_analysis(training_results, train_target, [DECISION_TREE, XGBOOST])
show("outputs/figures/sensitivity_thresholds.png")""")
    add_text("""Cheaper offers and stronger offers lower the best cutoff. With a 10% boost and a cost of $6 or more, no cutoff makes a profit.

> **Takeaway:** the best cutoff is a business choice, and 0.5 is rarely the right one.""")

    add_text(
        make_heading(12)
        + """If a model says 0.30, about 30% of those sessions should buy. That is called **calibration**. With good probabilities the cutoff needs no search at all: send the offer when the probability is above 6 / (60 x 0.40) = **0.25**.

The dashed diagonal is a perfect model. The **Brier score** is the average squared error of the probabilities, so lower is better."""
    )
    add_module("calibration")
    add_code(
        """calibration_table = run_calibration_analysis(
    models, [DECISION_TREE, XGBOOST], train_features, train_target, test_features, test_target
)
show("outputs/figures/calibration_all_models.png", width=600)
show("outputs/figures/calibration_before_after.png", width=600)
calibration_table.set_index("Model").T.style.format(precision=3, na_rep="")""",
        "from predator.calibration import run_calibration_analysis",
    )
    add_text("""The tree's raw probabilities average 0.28 although only 15.5% of sessions buy, because the balanced class weights push them up. After calibration they average 0.15 and the Brier score drops from 0.109 to 0.072.

> **Takeaway:** calibrated probabilities with the simple 0.25 rule earn **$4,086** on the test set, more than the searched cutoff on raw probabilities ($3,870).""")

    add_text(
        make_heading(13)
        + """We put every test session in one of four groups (caught buyer, missed buyer, false alarm, correct non-buyer) and compare them."""
    )
    add_module("errors")
    add_code(
        """best_threshold = chosen_thresholds[best_model_name]["best_profit"]
sessions = run_error_analysis(
    models[best_model_name], best_model_name, test_features, test_target, best_threshold
)
show("outputs/figures/error_analysis.png")
show("outputs/figures/error_probability_histogram.png", width=650)""",
        "from predator.errors import run_error_analysis",
    )
    add_code("""with open("outputs/error_analysis.md") as file:
    text = file.read()
display(Markdown(text.replace("# ", "## ")))""")

    add_text(
        make_heading(14)
        + """1. **PageValues is the deciding signal.** Every model that works well depends on it, and it may leak part of the answer.
2. **The Decision Tree is the best main model.** It comes close to XGBoost and we can read every decision it makes.
3. **XGBoost is a little better, and the difference is real** (p = 0.004), but nobody can read it like a flowchart.
4. **KNN and Naive Bayes do not fit this data well.**
5. **The cutoff is a business decision.** Calibrated probabilities turn it into one simple rule: send the offer above 0.25.
6. **Missed buyers look like people who only browse.** Fixing that needs more data about the visitor, such as past orders."""
    )

    notebook = nbformat.v4.new_notebook()
    notebook.cells = cells
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    notebook.metadata["language_info"] = {"name": "python"}

    # Number the cells, so building again does not change the file for no reason
    for i in range(len(cells)):
        cells[i]["id"] = f"cell-{i + 1}"
    return notebook


# Build both notebooks and save them
def main():
    walkthrough_path = PROJECT_FOLDER + "/notebooks/predator_walkthrough.ipynb"
    kaggle_path = PROJECT_FOLDER + "/kaggle/predator-kaggle.ipynb"
    nbformat.write(build_notebook(for_kaggle=False), walkthrough_path)
    nbformat.write(build_notebook(for_kaggle=True), kaggle_path)
    print("Saved", walkthrough_path)
    print("Saved", kaggle_path)


if __name__ == "__main__":
    main()
