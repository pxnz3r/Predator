# Finds out which features the models use to make their predictions.

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.tree import plot_tree

from predator.data import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, RANDOM_STATE, save_figure
from predator.evaluate import OUTPUTS_FOLDER, build_comparison_table, plot_roc_curves
from predator.models import DECISION_TREE, MODEL_COLORS, XGBOOST
from predator.preprocess import get_feature_names
from predator.style import BACKGROUND_COLOR, GRID_COLOR, NO_PURCHASE_COLOR, RED, RED_MAP, add_heading
from predator.train import train_all_models


# Bar chart of how much each feature helped the Decision Tree
def plot_tree_feature_importance(tree_pipeline):
    table = pd.DataFrame(
        {
            "feature": get_feature_names(tree_pipeline),
            "importance": tree_pipeline.named_steps["model"].feature_importances_,
        }
    )
    table = table.sort_values("importance", ascending=False)
    table.to_csv(OUTPUTS_FOLDER + "/tree_feature_importance.csv", index=False)

    # Sort the top 15 the other way so the biggest bar is at the top
    top_features = table.head(15)[::-1]
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.barh(
        top_features["feature"], top_features["importance"], color=MODEL_COLORS[DECISION_TREE], height=0.6
    )
    for i in range(len(top_features)):
        importance = top_features["importance"].iloc[i]
        axis.text(importance + 0.008, i, f"{importance:.1%}", va="center")
    axis.grid(axis="y", visible=False)
    axis.set_xticks([])
    axis.set_xlabel("Share of total impurity decrease")
    axis.set_title("Decision Tree feature importance (top 15)")
    save_figure(figure, "tree_feature_importance.png")
    return table


# Draw the first levels of the Decision Tree, because the full tree is too big to read
def plot_top_of_tree(tree_pipeline, max_depth=3):
    tree_model = tree_pipeline.named_steps["model"]
    figure, axis = plt.subplots(figsize=(30, 11))
    boxes = plot_tree(
        tree_model,
        max_depth=max_depth,
        feature_names=get_feature_names(tree_pipeline),
        class_names=["No purchase", "Purchase"],
        filled=True,
        rounded=True,
        precision=2,
        fontsize=11,
        ax=axis,
    )

    # Use our own colors: red boxes predict a purchase, light purple boxes predict no purchase
    for box in boxes:
        background = box.get_bbox_patch()
        if background is None:
            continue
        background.set_edgecolor(BACKGROUND_COLOR)
        if "class = Purchase" in box.get_text():
            background.set_facecolor(RED)
            box.set_color("white")
        elif "class = No purchase" in box.get_text():
            background.set_facecolor(NO_PURCHASE_COLOR)
        else:
            background.set_facecolor(GRID_COLOR)

    depth = tree_model.get_depth()
    leaves = tree_model.get_n_leaves()
    axis.set_title(
        f"Top {max_depth} levels of the trained Decision Tree (full depth: {depth}, leaves: {leaves})",
        fontsize=24,
    )
    return save_figure(figure, "decision_tree_top_levels.png")


# Shuffle one column at a time and measure how much the score drops
# A big drop means the model needs that column
def permutation_importance_all_models(models, test_features, test_target, filename_prefix=""):
    print("Calculating permutation importance, this takes a minute...")
    table = pd.DataFrame(index=test_features.columns)
    for model_name in models:
        result = permutation_importance(
            models[model_name],
            test_features,
            test_target,
            scoring="roc_auc",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        table[model_name] = result.importances_mean

    # Put the features that matter most for all models at the top
    average = table.mean(axis=1).sort_values(ascending=False)
    table = table.loc[average.index]
    table.round(4).to_csv(
        OUTPUTS_FOLDER + "/" + filename_prefix + "permutation_importance.csv", index_label="feature"
    )

    title = "Permutation importance: drop in test ROC-AUC when a feature is shuffled"
    if filename_prefix != "":
        title = title + "\n(models retrained without PageValues)"

    figure, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        table,
        annot=True,
        fmt=".3f",
        cmap=RED_MAP,
        vmin=0,
        linewidths=2,
        linecolor=BACKGROUND_COLOR,
        cbar_kws={"label": "Drop in ROC-AUC"},
        ax=axis,
    )
    axis.set_title(title)
    axis.set_ylabel("")
    axis.tick_params(axis="x", rotation=20)
    save_figure(figure, filename_prefix + "permutation_importance.png")
    return table


# Get the names of the most important features of one model
def get_top_features(importance_table, model_name, count):
    return list(importance_table[model_name].sort_values(ascending=False).index[:count])


# Train all the models again without PageValues to see how much they depend on it
def run_ablation(train_features, train_target, test_features, test_target, full_table, full_importance):
    print("Training again without PageValues...")
    numerical_features = NUMERICAL_FEATURES.copy()
    numerical_features.remove("PageValues")
    train_features = train_features.drop(columns="PageValues")
    test_features = test_features.drop(columns="PageValues")

    results = train_all_models(train_features, train_target, numerical_features, CATEGORICAL_FEATURES)
    models = {}
    for model_name in results:
        models[model_name] = results[model_name]["pipeline"]

    new_table = build_comparison_table(models, results, test_features, test_target, "ablation_")
    plot_roc_curves(
        models, test_features, test_target, "ablation_roc_curves.png", "ROC curves without PageValues"
    )

    # Put the old and new scores next to each other
    metrics = pd.DataFrame()
    metrics["Model"] = full_table["Model"]
    metrics["F1 (all features)"] = full_table["F1"]
    metrics["F1 (no PageValues)"] = new_table["F1"]
    metrics["ROC-AUC (all features)"] = full_table["ROC-AUC"]
    metrics["ROC-AUC (no PageValues)"] = new_table["ROC-AUC"]
    metrics["F1 change"] = new_table["F1"] - full_table["F1"]
    metrics["ROC-AUC change"] = new_table["ROC-AUC"] - full_table["ROC-AUC"]
    metrics = metrics.round(3)
    metrics.to_csv(OUTPUTS_FOLDER + "/ablation_metrics.csv", index=False)
    plot_ablation_scores(metrics)

    new_importance = permutation_importance_all_models(models, test_features, test_target, "ablation_")

    # Compare the 5 most important features before and after
    rows = []
    for model_name in models:
        rows.append(
            {
                "Model": model_name,
                "Top 5 with all features": ", ".join(get_top_features(full_importance, model_name, 5)),
                "Top 5 without PageValues": ", ".join(get_top_features(new_importance, model_name, 5)),
            }
        )
    top_features = pd.DataFrame(rows)
    top_features.to_csv(OUTPUTS_FOLDER + "/ablation_top_features.csv", index=False)

    return {"metrics": metrics, "importance": new_importance, "top_features": top_features}


# Bar chart of the scores with and without PageValues
def plot_ablation_scores(metrics):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    scores = ["F1", "ROC-AUC"]
    bar_width = 0.38

    for i in range(2):
        for j in range(len(metrics)):
            # Only the first pair of bars gets a label, so the legend has no repeats
            with_label = None
            without_label = None
            if j == 0:
                with_label = "All features"
                without_label = "Without PageValues"

            with_score = metrics[scores[i] + " (all features)"][j]
            without_score = metrics[scores[i] + " (no PageValues)"][j]
            left = j - bar_width / 2
            right = j + bar_width / 2
            axes[i].bar(left, with_score, bar_width - 0.03, color=RED, label=with_label)
            axes[i].bar(right, without_score, bar_width - 0.03, color=NO_PURCHASE_COLOR, label=without_label)
            axes[i].text(left, with_score + 0.015, f"{with_score:.2f}", ha="center", fontsize=10)
            axes[i].text(right, without_score + 0.015, f"{without_score:.2f}", ha="center", fontsize=10)

        axes[i].set_xticks(range(len(metrics)), metrics["Model"], rotation=20, ha="right")
        axes[i].set_ylim(0, 1)
        axes[i].set_title(scores[i] + " on the test set")

    axes[1].legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1.0))
    add_heading(figure, "What happens when PageValues is removed?")
    figure.tight_layout()
    return save_figure(figure, "ablation_scores.png")


# Write a short text that compares the Decision Tree with XGBoost
def write_tree_vs_xgboost_comparison(comparison_table, models, importance_table):
    scores = comparison_table.set_index("Model")
    tree = scores.loc[DECISION_TREE]
    boost = scores.loc[XGBOOST]
    tree_model = models[DECISION_TREE].named_steps["model"]
    boost_model = models[XGBOOST].named_steps["model"]
    trees = boost_model.n_estimators

    tree_top = ", ".join(get_top_features(importance_table, DECISION_TREE, 3))
    boost_top = ", ".join(get_top_features(importance_table, XGBOOST, 3))
    auc_gap = boost["ROC-AUC"] - tree["ROC-AUC"]
    f1_gap = boost["F1"] - tree["F1"]

    text = f"""# Decision Tree vs XGBoost (benchmark): performance vs interpretability

| | Decision Tree | XGBoost (benchmark) |
|---|---|---|
| Test F1 | {tree["F1"]:.3f} | {boost["F1"]:.3f} |
| Test ROC-AUC | {tree["ROC-AUC"]:.3f} | {boost["ROC-AUC"]:.3f} |
| Precision / Recall | {tree["Precision"]:.3f} / {tree["Recall"]:.3f} | {boost["Precision"]:.3f} / {boost["Recall"]:.3f} |
| Size | 1 tree, depth {tree_model.get_depth()}, {tree_model.get_n_leaves()} leaves | {trees} trees, depth up to {boost_model.max_depth} |
| Top 3 features (permutation) | {tree_top} | {boost_top} |

**Performance.** XGBoost scores {auc_gap:+.3f} ROC-AUC and {f1_gap:+.3f} F1 compared with the Decision Tree. Boosting combines many small trees, each one correcting the errors of the previous ones, so it ranks sessions more smoothly than a single tree, whose probabilities jump in steps (one value per leaf).

**Interpretability.** The Decision Tree can be read as a flowchart: every prediction follows one path of yes/no questions, which we can print for any session (the Streamlit app does this). XGBoost adds up {trees} trees, so no single path explains a prediction; we need outside tools such as permutation importance to see what it relies on.

**Agreement.** Both models rely on the same main signal: the top features are {tree_top} for the tree and {boost_top} for XGBoost.

**Verdict.** If the small gain in score matters more than being able to explain each decision, XGBoost is the stronger benchmark. For a shop team that needs to understand and trust the rules, the Decision Tree gives most of the performance with full transparency.
"""

    with open(OUTPUTS_FOLDER + "/tree_vs_xgboost.md", "w") as file:
        file.write(text)
    return text


# List the questions the Decision Tree asked about one session
def describe_decision_path(tree_pipeline, session):
    tree = tree_pipeline.named_steps["model"].tree_
    names = get_feature_names(tree_pipeline)

    # sklearn trees compare numbers as float32, so we do the same to follow the same path
    values = tree_pipeline.named_steps["preprocess"].transform(session)[0]
    float32_values = values.astype("float32")

    # Start at the top of the tree and go down until we reach a leaf
    # A leaf has no question, and sklearn marks it with a negative feature number
    rules = []
    node = 0
    while tree.feature[node] >= 0:
        name = names[tree.feature[node]]
        value = values[tree.feature[node]]
        limit = tree.threshold[node]
        goes_left = float32_values[tree.feature[node]] <= limit

        # A one-hot column like Month_Nov is easier to read as "Month is Nov"
        rule = ""
        for feature in CATEGORICAL_FEATURES:
            if name.startswith(feature + "_"):
                category = name.replace(feature + "_", "")
                if goes_left:
                    rule = f"{feature} is not {category}"
                else:
                    rule = f"{feature} is {category}"

        # The other columns are normal numbers
        if rule == "":
            if goes_left:
                rule = f"{name} is {value:.2f}, which is <= {limit:.2f}"
            else:
                rule = f"{name} is {value:.2f}, which is > {limit:.2f}"
        rules.append(rule)

        if goes_left:
            node = tree.children_left[node]
        else:
            node = tree.children_right[node]
    return rules


# Show how the prediction changes when only one feature changes
def plot_partial_dependence(models, model_names, train_features):
    print("Drawing the partial dependence plots...")
    features = ["PageValues", "Month", "ExitRates"]
    sample = train_features.sample(n=2000, random_state=RANDOM_STATE)
    figure, axes = plt.subplots(len(model_names), 3, figsize=(15, 4 * len(model_names)))

    for i in range(len(model_names)):
        color = MODEL_COLORS[model_names[i]]
        PartialDependenceDisplay.from_estimator(
            models[model_names[i]],
            sample,
            features=features,
            categorical_features=["Month"],
            response_method="predict_proba",
            ax=axes[i],
            line_kw={"color": color},
        )

        # Month is drawn with bars, so color those too
        for axis in axes[i]:
            for bar in axis.patches:
                bar.set_color(color)
        axes[i][0].set_ylabel(model_names[i] + "\npredicted probability")
        axes[i][1].set_ylabel("")
        axes[i][2].set_ylabel("")

    add_heading(figure, "Partial dependence: average predicted purchase probability")
    figure.tight_layout()
    return save_figure(figure, "partial_dependence.png")
