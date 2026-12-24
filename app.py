"""
app.py - Streamlit demo for Predator.

Run it from the project folder (after python main.py):
    streamlit run app.py

The app opens on the hunt: a small shop (the page in hunt_page/) that
judges the visit. The evidence room holds the three pages below.

Page 0 (Overview): what the project is and how to use and read the app.
Page 1 (Predict a session): enter a session's features and see the
purchase probability, the decision at the business threshold and the
main factors behind the prediction.
Page 2 (Model comparison): the comparison tables and key figures.
"""

import datetime
import json
import os

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from predator.explain import describe_decision_path
from predator.hunt import judge_visits
from predator.models import DECISION_TREE, MODEL_NAMES
from predator.predict import load_model_by_name, predict_session, prepare_session
from predator.threshold import break_even_probability, find_best_profit_threshold
from predator.train import MODELS_FOLDER, OUT_OF_FOLD_FILE, load_out_of_fold_probabilities

OUTPUTS_FOLDER = "outputs"
FIGURES_FOLDER = os.path.join(OUTPUTS_FOLDER, "figures")
EXAMPLES_FOLDER = "examples"
HUNT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hunt_page")
LOGO_FILE = os.path.join("assets", "logo.png")
ICON_FILE = os.path.join("assets", "favicon.png")

# The hunt covers the whole window, so Streamlit's own header, sidebar and
# padding are hidden. These rules are only on the page while the hunt is open.
HUNT_STYLE = """
<style>
[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stMain"] { overflow: hidden; }
[data-testid="stMainBlockContainer"] { padding: 0; }
/* No fading while Python is judging the visit. */
[data-stale="true"] { opacity: 1 !important; }
iframe[title$=".hunt"] {
  position: fixed; inset: 0; z-index: 999999; border: 0;
  width: 100vw !important; height: 100vh !important; height: 100dvh !important;
}
</style>
"""

# Readable label for every dataset column.
FEATURE_LABELS = {
    "Administrative": "Account pages",
    "Administrative_Duration": "Time on account pages (s)",
    "Informational": "Info pages",
    "Informational_Duration": "Time on info pages (s)",
    "ProductRelated": "Product pages",
    "ProductRelated_Duration": "Time on product pages (s)",
    "BounceRates": "Bounce rate",
    "ExitRates": "Exit rate",
    "PageValues": "Page value",
    "SpecialDay": "Closeness to a holiday",
    "Month": "Month",
    "OperatingSystems": "Operating system",
    "Browser": "Browser",
    "Region": "Region",
    "TrafficType": "Traffic source",
    "VisitorType": "Visitor type",
    "Weekend": "Weekend visit",
}

# Help text: what the label can't say, plus the dataset column name.
FEATURE_HELP = {
    "Administrative": "Login, profile and other account pages.",
    "Administrative_Duration": "",
    "Informational": "Shipping, contact and other information pages.",
    "Informational_Duration": "",
    "ProductRelated": "",
    "ProductRelated_Duration": "",
    "BounceRates": "Average share of visitors who left right after entering the pages seen (0 to 0.2).",
    "ExitRates": "Average share of page views that were the last of a session, for the pages seen (0 to 0.2).",
    "PageValues": "Average value of the pages seen, based on pages that led to purchases before. 0 = none.",
    "SpecialDay": "0 = not near a holiday like Valentine's Day, 1 = the peak day.",
    "Month": "The dataset has no January or April.",
    "OperatingSystems": "A code; the dataset doesn't say which system it is.",
    "Browser": "A code; the dataset doesn't say which browser it is.",
    "Region": "A code; the dataset doesn't name the regions.",
    "TrafficType": "How the visitor arrived (ad, search, direct...), as a code.",
    "VisitorType": "",
    "Weekend": "",
}

COUNT_FEATURES = ["Administrative", "Informational", "ProductRelated"]
DURATION_FEATURES = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]

# Figures with several plots side by side. On a narrow screen they keep a
# readable height and scroll sideways instead of shrinking.
WIDE_FIGURES = [
    "ablation_scores.png",
    "confusion_matrices.png",
    "decision_tree_top_levels.png",
    "error_analysis.png",
    "learning_curves.png",
    "metric_comparison.png",
    "partial_dependence.png",
    "profit_vs_threshold.png",
    "sensitivity_thresholds.png",
    "slice_scores.png",
    "validation_curves.png",
]

# Layout rules for tablets and phones. They look at the width of the main
# area, not the window, because the open sidebar takes 300 px of it.
RESPONSIVE_STYLE = """
<style>
[data-testid="stMain"] { container: main / inline-size; }

/* Pass the theme's page colour down, so the pinned result can cover the
   inputs that scroll under it. */
.stApp :has(.st-key-result_summary), .st-key-result_summary { background-color: inherit; }

/* Tablet, or a laptop with the sidebar open: one column. */
@container main (max-width: 759px) {
  .st-key-overview_columns > * > [data-testid="stHorizontalBlock"],
  .st-key-predict_columns > * > [data-testid="stHorizontalBlock"] {
    flex-direction: column;
    flex-wrap: nowrap;
    gap: 1.5rem;
  }
  .st-key-overview_columns > * > * > [data-testid="stColumn"],
  .st-key-predict_columns > * > * > [data-testid="stColumn"] {
    width: 100%;
    flex: none;
  }

  /* The result goes above the inputs and stays in view while they scroll.
     display: contents lets its two parts be placed on their own. */
  .st-key-predict_columns > * > * > [data-testid="stColumn"]:last-child,
  .st-key-predict_columns > * > * > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] {
    display: contents;
  }
  [data-testid="stLayoutWrapper"]:has(> .st-key-result_summary) {
    order: -1;
    position: sticky;
    top: 60px;
    z-index: 5;
  }
  .st-key-result_summary {
    display: grid;
    grid-template-columns: 1fr auto;
    align-items: center;
    gap: 0 1rem;
    padding: 0.5rem 0 1.25rem;
    border-bottom: 1px solid color-mix(in srgb, currentColor 15%, transparent);
  }
  .st-key-result_summary > :last-child { grid-column: 1 / -1; }
  .st-key-result_summary h2 { font-size: 1.375rem; padding: 0; }
  .st-key-result_summary [data-testid="stMetricValue"] { font-size: 1.625rem; line-height: 1.2; }

  /* Room for the table buttons, which would cover the heading. */
  [data-testid="stElementContainer"]:has([data-testid="stDataFrame"]) { margin-top: 1.75rem; }
}

/* Phone: one input per row, less empty space, figures that scroll. */
@container main (max-width: 559px) {
  [data-testid="stMainBlockContainer"] { padding-top: 4.5rem; padding-bottom: 4rem; }
  [data-testid="stMainBlockContainer"] h1 { font-size: 2rem; }
  .st-key-input_columns > * > [data-testid="stHorizontalBlock"] { flex-direction: column; }
  .st-key-input_columns > * > * > [data-testid="stColumn"] { width: 100%; flex: none; }
  [class*="st-key-wide_figure_"] { overflow-x: auto; }
  [class*="st-key-wide_figure_"] :has(img) { width: max-content; max-width: none; }
  [class*="st-key-wide_figure_"] img { height: 280px; width: auto !important; max-width: none; }
  .st-key-wide_figure_error_analysis img, .st-key-wide_figure_partial_dependence img { height: 440px; }
  .st-key-wide_figure_decision_tree_top_levels img { height: 520px; }
}

/* A phone on its side is too short to give up room for a pinned result. */
@media (max-height: 500px) {
  [data-testid="stLayoutWrapper"]:has(> .st-key-result_summary) { position: static !important; }
}

/* Touch: 44 px targets, and 16 px text so phones don't zoom into a field. */
@media (pointer: coarse), (max-width: 640px) {
  [data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] [role="group"] { height: 44px; }
  [data-testid="stNumberInputField"], [data-testid="stSelectbox"] input { font-size: 16px; }
  [data-testid="stNumberInputContainer"] button { min-width: 44px; }
  [data-testid="stTab"], [data-testid="stRadioOption"], [data-testid="stCheckbox"] > label,
  [data-testid="stExpander"] summary { min-height: 44px; align-items: center; }
}
</style>
"""


def feature_help(feature):
    """
    Help text for one input: the explanation and the dataset column name.

    Input:
        feature: the feature name.
    Returns:
        The help text (Markdown).
    """
    column = f"Column: `{feature}`"
    if FEATURE_HELP[feature]:
        return FEATURE_HELP[feature] + "  \n" + column
    return column


def readable_rule(rule):
    """
    Swap the column name at the start of a decision-path rule for its label.

    Input:
        rule: e.g. "PageValues is 0.00, which is <= 0.94".
    Returns:
        e.g. "Page value is 0.00, which is <= 0.94".
    """
    for feature, label in FEATURE_LABELS.items():
        if rule.startswith(feature + " "):
            return label + rule[len(feature) :]
    return rule


def load_everything():
    """
    Load model_info.json and every saved model.

    Streamlit re-runs this whole script after every click, so we keep the
    loaded models in st.session_state and only read the files the first time.

    Returns:
        (model_info, models, out_of_fold) where models is a dictionary
        name -> pipeline and out_of_fold holds the out-of-fold training
        probabilities used to re-tune the threshold.
    """
    if "models" not in st.session_state:
        with open(os.path.join(MODELS_FOLDER, "model_info.json")) as file:
            model_info = json.load(file)
        models = {}
        for model_name in MODEL_NAMES:
            models[model_name] = load_model_by_name(model_name, model_info)
        st.session_state["model_info"] = model_info
        st.session_state["models"] = models
        st.session_state["out_of_fold"] = load_out_of_fold_probabilities()
    return st.session_state["model_info"], st.session_state["models"], st.session_state["out_of_fold"]


def models_are_available():
    """
    Check that main.py has been run and the saved models exist.

    Returns:
        True if model_info.json, the out-of-fold probabilities and every
        model file are present.
    """
    info_path = os.path.join(MODELS_FOLDER, "model_info.json")
    if not os.path.isfile(info_path) or not os.path.isfile(os.path.join(MODELS_FOLDER, OUT_OF_FOLD_FILE)):
        return False
    with open(info_path) as file:
        model_files = json.load(file)["model_files"]
    for file_name in model_files.values():
        if not os.path.isfile(os.path.join(MODELS_FOLDER, file_name)):
            return False
    return True


def load_starting_values(choice, model_info):
    """
    Get the values the input widgets start with.

    Input:
        choice: "Typical session", "Example buyer" or "Example browser".
        model_info: the saved model information (holds the typical values).
    Returns:
        A dictionary feature name -> value.
    """
    if choice == "Example buyer":
        path = os.path.join(EXAMPLES_FOLDER, "session_buyer.json")
    elif choice == "Example browser":
        path = os.path.join(EXAMPLES_FOLDER, "session_browser.json")
    else:
        return dict(model_info["default_values"])

    with open(path) as file:
        return json.load(file)


def number_input(feature, start_values, model_info, key_prefix):
    """
    Draw one numeric input box for a feature.

    Inputs:
        feature: the feature name.
        start_values: starting values for the inputs.
        model_info: holds the min/max seen in training.
        key_prefix: makes the widget key unique per starting choice.
    Returns:
        The number the user entered.
    """
    lowest, highest = model_info["feature_ranges"][feature]
    if feature in COUNT_FEATURES:
        return st.number_input(
            FEATURE_LABELS[feature],
            min_value=0,
            max_value=int(highest * 2),
            value=int(start_values[feature]),
            step=1,
            help=feature_help(feature),
            key=key_prefix + feature,
        )
    if feature in ["BounceRates", "ExitRates", "SpecialDay"]:
        return st.number_input(
            FEATURE_LABELS[feature],
            min_value=0.0,
            max_value=float(highest),
            value=float(start_values[feature]),
            step=0.01,
            format="%.3f",
            help=feature_help(feature),
            key=key_prefix + feature,
        )
    if feature in DURATION_FEATURES:
        number_format = "%.0f"
    else:
        number_format = "%.2f"
    return st.number_input(
        FEATURE_LABELS[feature],
        min_value=0.0,
        value=float(start_values[feature]),
        step=10.0,
        format=number_format,
        help=feature_help(feature),
        key=key_prefix + feature,
    )


def choice_input(feature, start_values, model_info, key_prefix):
    """
    Draw one drop-down box for a categorical feature.

    Inputs:
        feature: the feature name.
        start_values: starting values for the inputs.
        model_info: holds the allowed categories.
        key_prefix: makes the widget key unique per starting choice.
    Returns:
        The category the user picked.
    """
    options = model_info["category_options"][feature]
    if feature == "Month":
        month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        options = [month for month in month_order if month in options]
    start_value = start_values[feature]
    start_index = options.index(start_value) if start_value in options else 0
    return st.selectbox(
        FEATURE_LABELS[feature],
        options,
        index=start_index,
        help=feature_help(feature),
        key=key_prefix + feature,
    )


def probability_bar(probability, threshold):
    """
    One bar from 0 to 100%: the purchase probability, with the business
    threshold drawn as a line across it. Plain HTML in the text colour, so
    it looks right in the light and the dark theme.

    Inputs:
        probability: the predicted purchase probability.
        threshold: the business threshold.
    Returns:
        The HTML for st.markdown.
    """
    filled = min(max(probability, 0.0), 1.0) * 100
    line = min(max(threshold, 0.0), 1.0) * 100
    return f"""
<div style="position: relative; height: 12px; margin: 14px 0 6px; border-radius: 6px;
            background: color-mix(in srgb, currentColor 12%, transparent);">
  <div style="width: {filled:.1f}%; height: 100%; border-radius: 6px;
              background: color-mix(in srgb, currentColor 55%, transparent);"></div>
  <div style="position: absolute; left: calc({line:.1f}% - 1px); top: -6px; bottom: -6px;
              width: 2px; border-radius: 1px; background: currentColor;"></div>
</div>
<div style="display: flex; justify-content: space-between; font-size: 0.8rem; opacity: 0.6;">
  <span>0%</span><span>100%</span>
</div>
"""


def show_prediction_page(model_info, models, model_name, threshold):
    """
    Page 1: inputs, prediction, decision and the factors behind it.

    Inputs:
        model_info: the saved model information.
        models: dictionary name -> pipeline.
        model_name: the model picked in the sidebar.
        threshold: the business threshold picked in the sidebar.
    Returns:
        Nothing (draws on the page).
    """
    with st.container(key="predict_columns"):
        column_inputs, column_result = st.columns([3, 2], gap="large")

    with column_inputs:
        start_choice = st.radio(
            "Start from",
            ["Typical session", "Example buyer", "Example browser"],
            horizontal=True,
            help="Typical session = median or most common values from the training data. "
            "The examples are real sessions from the dataset.",
        )
        start_values = load_starting_values(start_choice, model_info)
        key_prefix = start_choice + "_"

        session_values = {}
        with st.container(key="input_columns"):
            column_pages, column_behaviour = st.columns(2)
        with column_pages:
            st.subheader("Pages visited", anchor=False)
            for feature in COUNT_FEATURES + DURATION_FEATURES:
                session_values[feature] = number_input(feature, start_values, model_info, key_prefix)
        with column_behaviour:
            st.subheader("Behaviour", anchor=False)
            for feature in ["PageValues", "BounceRates", "ExitRates", "SpecialDay"]:
                session_values[feature] = number_input(feature, start_values, model_info, key_prefix)
            for feature in ["Month", "VisitorType"]:
                session_values[feature] = choice_input(feature, start_values, model_info, key_prefix)
            session_values["Weekend"] = st.checkbox(
                FEATURE_LABELS["Weekend"],
                value=bool(start_values["Weekend"]),
                help=feature_help("Weekend"),
                key=key_prefix + "Weekend",
            )
        with st.expander("Traffic, region and device codes"):
            column_left, column_right = st.columns(2)
            with column_left:
                for feature in ["TrafficType", "Region"]:
                    session_values[feature] = choice_input(feature, start_values, model_info, key_prefix)
            with column_right:
                for feature in ["Browser", "OperatingSystems"]:
                    session_values[feature] = choice_input(feature, start_values, model_info, key_prefix)

    session = prepare_session(session_values)
    result = predict_session(models[model_name], session, threshold)

    with column_result:
        result_summary = st.container(key="result_summary")
        result_details = st.container(key="result_details")

    with result_summary:
        if result["passes_threshold"]:
            st.header("Send the discount offer", anchor=False)
        else:
            st.header("Don't send the offer", anchor=False)
        st.metric("Purchase probability", "{:.1%}".format(result["probability"]))
        st.markdown(probability_bar(result["probability"], threshold), unsafe_allow_html=True)

    with result_details:
        st.caption(
            f"The line marks the business threshold, {threshold:.2f}: the offer goes out when the "
            f"probability reaches it. At the default 0.5 cutoff the model predicts {result['label']}."
        )
        if model_name == "Naive Bayes (baseline)":
            st.caption(
                "Naive Bayes gives extreme, badly calibrated probabilities on this data. "
                "Treat it as a baseline only."
            )

        if model_name == DECISION_TREE:
            st.subheader("Decision path", anchor=False)
            rules = describe_decision_path(models[DECISION_TREE], session)
            for step_number, rule in enumerate(rules, start=1):
                st.markdown(f"{step_number}. {readable_rule(rule)}")
        else:
            st.caption("Pick the Decision Tree in the sidebar to see the rules it followed for this session.")

    st.divider()
    st.subheader("What drives this model", anchor=False)
    importance = pd.Series(model_info["permutation_importance"][model_name]).sort_values(ascending=False)
    importance = importance.head(8).rename(index=FEATURE_LABELS)
    st.bar_chart(importance.rename("Drop in ROC-AUC").to_frame(), horizontal=True)
    st.caption(
        "How much the model's test ROC-AUC drops when an input is shuffled. "
        "This describes the model overall, not this one session."
    )


def show_table(title, file_name):
    """
    Show a CSV table from outputs/ if it exists.

    Inputs:
        title: the heading to show.
        file_name: the CSV file name inside outputs/.
    Returns:
        Nothing.
    """
    path = os.path.join(OUTPUTS_FOLDER, file_name)
    if os.path.isfile(path):
        st.subheader(title, anchor=False)
        st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")


def show_figure(file_name):
    """
    Show an image from outputs/figures/ if it exists. Every figure has its
    own title, so no caption is added.

    Input:
        file_name: the image file name.
    Returns:
        Nothing.
    """
    path = os.path.join(FIGURES_FOLDER, file_name)
    if not os.path.isfile(path):
        return
    if file_name in WIDE_FIGURES:
        with st.container(key="wide_figure_" + file_name.replace(".png", "")):
            st.image(path, width="stretch")
    else:
        st.image(path, width="stretch")


def show_comparison_page(model_info):
    """
    Page 2: model comparison tables and key figures, one tab per question.

    Input:
        model_info: the saved model information.
    Returns:
        Nothing.
    """
    st.markdown(
        "Best model by cross-validated F1: **" + model_info["best_model"] + "**. "
        "XGBoost is a benchmark beyond the course; the Decision Tree and KNN are the main models."
    )
    # Only the open tab is filled in, so the first load doesn't have to
    # prepare every figure in the project.
    scores_tab, threshold_tab, drivers_tab, ablation_tab, errors_tab, reliability_tab = st.tabs(
        ["Scores", "Threshold", "What drives predictions", "Without PageValues", "Errors", "Reliability"],
        key="comparison_tab",
        on_change="rerun",
    )
    if scores_tab.open:
        with scores_tab:
            show_table("Test-set scores (threshold 0.5)", "model_comparison.csv")
            show_figure("metric_comparison.png")
            show_figure("roc_curves.png")
            show_figure("confusion_matrices.png")
            show_table("95% bootstrap confidence intervals (test set)", "confidence_intervals.csv")
            show_table("McNemar's test: do two models make different mistakes?", "mcnemar_tests.csv")
    if threshold_tab.open:
        with threshold_tab:
            show_table("Default vs best F1 vs best profit", "threshold_comparison.csv")
            show_figure("profit_vs_threshold.png")
            show_figure("sensitivity_thresholds.png")
    if drivers_tab.open:
        with drivers_tab:
            show_figure("permutation_importance.png")
            show_figure("partial_dependence.png")
            show_figure("decision_tree_top_levels.png")
    if ablation_tab.open:
        with ablation_tab:
            show_table("Scores without PageValues", "ablation_metrics.csv")
            show_figure("ablation_scores.png")
    if errors_tab.open:
        with errors_tab:
            show_figure("error_analysis.png")
            show_figure("slice_scores.png")
    if reliability_tab.open:
        with reliability_tab:
            show_figure("learning_curves.png")
            show_figure("validation_curves.png")
            show_table("Calibration before and after isotonic calibration", "calibration_summary.csv")
            show_figure("calibration_before_after.png")


REPO_URL = "https://github.com/pxnz3r/Predator"


def show_overview_page(model_info):
    """
    Page 0: what the project is, how to use the app and how to read it,
    for someone who arrives with only the link.

    Input:
        model_info: the saved model information.
    Returns:
        Nothing.
    """
    with st.container(key="overview_columns"):
        column_text, column_side = st.columns([3, 2], gap="large")

    with column_text:
        st.markdown(
            "Predator predicts whether a visit to an online shop will end in a purchase, using only "
            "what the visitor did during that visit: the pages they opened, how long they stayed, "
            "how valuable those pages were, the month and the kind of visitor. It then decides "
            "whether the shop should send that visitor a discount offer, by weighing what the offer "
            "costs against the profit it could win."
        )
        st.markdown(
            "It is a machine learning course project. The Decision Tree and KNN are the course "
            "models; Naive Bayes is a simple baseline and XGBoost a stronger benchmark to compare "
            "them against."
        )

        st.subheader("How to use it", anchor=False)
        st.markdown(
            "1. Open **Predict a session** and pick where to start: a typical session, a real "
            "buyer or a real browser from the dataset.\n"
            "2. Change any input. The decision and the purchase probability update as you go.\n"
            "3. In the sidebar, switch the model or change the business assumptions. The business "
            "threshold moves to the most profitable value for them. On a phone, the sidebar opens "
            "from the arrow at the top left.\n"
            "4. Pick the **Decision Tree** to see the exact questions it asked about the session.\n"
            "5. Open **Model comparison** for the scores, charts and tests behind every model."
        )

        st.subheader("How to read the result", anchor=False)
        st.markdown(
            "**Purchase probability** is the model's estimate that this visit ends in an order.\n\n"
            "**Business threshold** is the probability at which sending an offer pays off on "
            "average. It starts at the value that earned the most on the training data for the "
            "assumptions in the sidebar. The offer goes out when the probability reaches it.\n\n"
            "**Break-even probability** is where one offer exactly pays for itself: offer cost "
            "divided by the profit the offer secures from a buyer.\n\n"
            "The profit, cost and boost values are illustrative, not from a real shop."
        )

        st.subheader("What it found", anchor=False)
        st.markdown(
            "- **Page value decides most predictions.** 56% of sessions that reached a page with "
            "value bought, against 3.9% of the rest. It is the top input for every model.\n"
            "- **Season comes second.** November has the highest purchase rate (25%), February "
            "the lowest (1.6%).\n"
            "- **The Decision Tree is nearly as good as XGBoost** (F1 0.627 against 0.645 on the "
            "test set) and stays fully readable.\n"
            "- **0.5 is rarely the best cutoff.** The most profitable threshold moves a lot with "
            "the offer's cost and effect, which is why the sidebar lets you change them."
        )

        st.subheader("Limits", anchor=False)
        st.markdown(
            "Page value is computed from purchases that followed each page. If those include the "
            "visit's own purchase, the scores are optimistic: without it the Decision Tree's F1 "
            "drops to 0.384, so real performance likely lies between the two. Traffic source, "
            "region, browser and operating system are anonymous codes in the data, so they can't "
            "be named here."
        )

    with column_side:
        st.subheader("The models", anchor=False)
        st.markdown(
            "- **Decision Tree**: a flowchart of yes/no questions learned from the data.\n"
            "- **KNN**: looks up the most similar past sessions. The undersampled version trains "
            "on as many browsers as buyers.\n"
            "- **Naive Bayes**: a simple probabilistic baseline.\n"
            "- **XGBoost**: a series of small trees, each fixing the last one's mistakes.\n\n"
            f"Best by cross-validated F1: **{model_info['best_model']}**."
        )

        st.subheader("The data", anchor=False)
        st.markdown(
            "12,330 sessions from one year of a real online shop, 15.5% of them ending in a "
            "purchase. [Online Shoppers Purchasing Intention Dataset]"
            "(https://archive.ics.uci.edu/dataset/468), Sakar et al. 2018, UCI Machine Learning "
            "Repository, CC BY 4.0. The models were tested once, on 2,466 sessions held back "
            "from training."
        )

        st.subheader("More", anchor=False)
        st.markdown(
            f"- [Source code on GitHub]({REPO_URL})\n"
            f"- [Full results]({REPO_URL}/blob/main/docs/results.md)\n"
            f"- [Methodology]({REPO_URL}/blob/main/docs/methodology.md)\n"
            f"- [Model card]({REPO_URL}/blob/main/docs/model_card.md)"
        )


def show_hunt(model_info, models):
    """
    The hunt: draw the shop full screen and answer what it sends back.

    Inputs:
        model_info: the saved model information.
        models: dictionary name -> pipeline.
    Returns:
        Nothing.
    """
    st.html(HUNT_STYLE)
    hunt = components.declare_component("hunt", path=HUNT_FOLDER)
    value = hunt(result=st.session_state.get("hunt_result"), key="hunt", default=None)

    # The component keeps sending its last value, so each id is handled once
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return
    if value["id"] == st.session_state.get("hunt_handled"):
        return

    if value.get("action") == "judge":
        st.session_state["hunt_handled"] = value["id"]
        st.session_state["hunt_result"] = judge_visits(
            value.get("visits"),
            value.get("returning") is True,
            datetime.date.today(),
            model_info,
            models,
            value["id"],
        )
        st.rerun()
    if value.get("action") == "evidence":
        st.session_state["hunt_handled"] = value["id"]
        st.session_state["hunt_result"] = None
        st.session_state["view"] = "evidence"
        st.rerun()


def main():
    """
    Build the whole app: the hunt, or the evidence room with its sidebar
    settings and three pages.

    Returns:
        Nothing.
    """
    st.set_page_config(page_title="Predator: purchase prediction", page_icon=ICON_FILE, layout="wide")

    if not models_are_available():
        st.title("Predator", anchor=False)
        st.error(
            "No trained models found in models/. Train them first by running this in the project folder:"
        )
        st.code("python main.py")
        st.stop()

    model_info, models, out_of_fold = load_everything()

    # A link ending in ?view=analysis skips the hunt
    if "view" not in st.session_state:
        if st.query_params.get("view") == "analysis":
            st.session_state["view"] = "evidence"
        else:
            st.session_state["view"] = "hunt"

    if st.session_state["view"] != "evidence":
        show_hunt(model_info, models)
        return

    st.html(RESPONSIVE_STYLE)
    st.image(LOGO_FILE, width=120)
    st.title("Predator", anchor=False)
    if st.button("Back to the hunt"):
        st.session_state["view"] = "hunt"
        st.rerun()

    with st.sidebar:
        best_model = model_info["best_model"]
        model_name = st.selectbox(
            "Model",
            MODEL_NAMES,
            index=MODEL_NAMES.index(best_model),
            format_func=lambda name: name + " · best" if name == best_model else name,
        )

        # The business assumptions start at the values main.py used. Changing
        # them re-tunes the threshold on the out-of-fold training
        # probabilities, exactly like main.py does (the test set is not used).
        assumptions = model_info["business_assumptions"]
        st.subheader("Business assumptions", anchor=False)
        order_profit = st.number_input(
            "Order profit ($)",
            min_value=1.0,
            value=float(assumptions["AVERAGE_ORDER_PROFIT"]),
            step=5.0,
            help="Average profit the shop makes on one order.",
        )
        offer_cost = st.number_input(
            "Offer cost ($)",
            min_value=0.0,
            value=float(assumptions["OFFER_COST"]),
            step=1.0,
            help="What one discount offer costs, whether or not the visitor buys.",
        )
        conversion_boost = st.number_input(
            "Offer conversion boost",
            min_value=0.01,
            max_value=1.0,
            value=float(assumptions["OFFER_CONVERSION_BOOST"]),
            step=0.05,
            help="Share of the order profit the offer secures for a real buyer. Illustrative, like the other two.",
        )

        best_threshold, best_profit = find_best_profit_threshold(
            out_of_fold["Revenue"].to_numpy(),
            out_of_fold[model_name].to_numpy(),
            order_profit,
            offer_cost,
            conversion_boost,
        )
        threshold = st.slider(
            "Business threshold",
            min_value=0.01,
            max_value=1.0,
            value=best_threshold,
            step=0.01,
            # A new key for every model and set of assumptions moves the
            # slider back to the best threshold when one of them changes.
            key=f"threshold-{model_name}-{order_profit}-{offer_cost}-{conversion_boost}",
            help="Send the offer when the purchase probability is at least this value. "
            "Starts at the threshold that maximised profit on the training data for these assumptions.",
        )
        if best_profit <= 0:
            st.caption("No threshold makes a profit with these assumptions: send no offers.")
        break_even = min(break_even_probability(order_profit, offer_cost, conversion_boost), 1.0)
        st.caption(
            f"Best for profit: {best_threshold:.2f}  \n"
            f"Best for F1: {model_info['thresholds'][model_name]['best_f1']:.2f}  \n"
            f"Break-even probability: {break_even:.2f}"
        )

    overview_tab, prediction_tab, comparison_tab = st.tabs(
        ["Overview", "Predict a session", "Model comparison"]
    )
    with overview_tab:
        show_overview_page(model_info)
    with prediction_tab:
        show_prediction_page(model_info, models, model_name, threshold)
    with comparison_tab:
        show_comparison_page(model_info)


main()
