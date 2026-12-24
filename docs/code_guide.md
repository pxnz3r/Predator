# Code guide

What each file does, its main functions, and how they connect.

## How the pieces connect

```mermaid
flowchart LR
  style["style.py<br/>chart colors and fonts"] --> data
  data["data.py<br/>find, load, check, EDA, split"] --> preprocess["preprocess.py<br/>ColumnTransformer pipelines"]
  models["models.py<br/>models + grids"] --> train
  preprocess --> train["train.py<br/>GridSearchCV, out-of-fold, save"]
  train --> evaluate["evaluate.py<br/>metrics, tables, plots"]
  train --> explain["explain.py<br/>importance, ablation"]
  train --> threshold["threshold.py<br/>profit threshold"]
  evaluate --> errors["errors.py<br/>error analysis"]
  evaluate --> significance["significance.py<br/>bootstrap, McNemar"]
  train --> curves["curves.py<br/>learning, validation curves"]
  threshold --> calibration["calibration.py<br/>reliability, isotonic"]
  threshold --> errors
  train --> files[("models/<br/>*.joblib + xgboost_benchmark.json + model_info.json")]
  files --> predict["predict.py<br/>command line"]
  files --> app["app.py<br/>Streamlit"]
```

`main.py` calls the steps in order. `predict.py` and `app.py` only read what `main.py` saved.

## `predator/style.py`

The colors of every chart are at the top of this file, so one change here changes them all.

| Function | What it does |
|---|---|
| `set_chart_style()` | Sets the fonts, background, grid and line width for all charts |
| `add_heading()` | Writes the main title of a figure in the top left corner |

## `predator/data.py`

| Function | What it does |
|---|---|
| `find_dataset()` | Returns the CSV path from `data/` or anywhere under `/kaggle/input/`, or `None` |
| `load_dataset(path=None)` | Reads the CSV, `Revenue` to 0/1; raises a friendly `FileNotFoundError` with download steps |
| `validate_dataset(data)` | Prints and returns missing values, duplicates, negatives, purchase rate; fails if a column is missing |
| `split_data(data)` | Stratified 80/20 split, returns `train_features, test_features, train_target, test_target` |
| `run_eda(data)` | Saves the class balance, distributions, purchase-rate and correlation plots |
| `save_figure(figure, filename)` | Saves a plot to `outputs/figures/` and closes it (used by every module) |

Also holds the shared constants: `NUMERICAL_FEATURES`, `CATEGORICAL_FEATURES`, `TARGET_COLUMN`, `RANDOM_STATE = 42`.

## `predator/preprocess.py`

| Function | What it does |
|---|---|
| `build_pipeline(model, ...)` | Joins the preprocessing and the model: `StandardScaler` (or passthrough for trees) + `OneHotEncoder(handle_unknown="ignore")` in a `ColumnTransformer`, then the model |
| `get_feature_names(fitted_pipeline)` | Column names after one-hot encoding, e.g. `Month_Nov` |
| `undersample_training_data(features, target)` | All buyers plus an equal random sample of non-buyers |

## `predator/models.py`

Model name constants (`DECISION_TREE`, `KNN`, `KNN_UNDERSAMPLED`, `NAIVE_BAYES`, `XGBOOST`), their roles, colours and file names.

| Function | What it does |
|---|---|
| `make_model(model_name, scale_pos_weight)` | Creates an untrained model by name; the comments explain each algorithm |
| `get_parameter_grids()` | The GridSearchCV grid for each model |
| `uses_scaling(model_name)` | `False` for the tree models |

## `predator/train.py`

| Function | What it does |
|---|---|
| `tune_model(...)` | GridSearchCV (5-fold stratified, F1) for one model; undersamples first for the undersampled KNN |
| `out_of_fold_probabilities(...)` | Hand-written 5-fold loop: a probability for every training session from a model that did not see it |
| `train_all_models(train_features, train_target, ...)` | Tunes all five models, adds out-of-fold probabilities and CV F1 |
| `save_models(results)` | joblib save of the fitted pipelines; the XGBoost model goes to its own JSON file because its pickles do not load across platforms (`predict.load_model_by_name()` loads one) |
| `save_model_info(info)` / `load_model_info()` | `models/model_info.json` for the app and CLI |
| `save_out_of_fold_probabilities(...)` / `load_out_of_fold_probabilities()` | `models/oof_probabilities.csv`, which the app re-tunes the threshold on |

## `predator/evaluate.py`

| Function | What it does |
|---|---|
| `build_comparison_table(...)` | Accuracy, precision, recall, F1 and ROC-AUC of all models in one table; saves `model_comparison.csv` and `classification_reports.txt` |
| `choose_best_model(table)` | Highest CV F1 |
| `evaluate_slices(...)` | Precision, recall and F1 per visitor type, month and region |
| `plot_roc_curves`, `plot_confusion_matrices`, `plot_metric_comparison` | Result plots |

## `predator/explain.py`

| Function | What it does |
|---|---|
| `plot_tree_feature_importance(tree_pipeline)` | Impurity-based importance bar chart |
| `plot_top_of_tree(tree_pipeline, max_depth=3)` | Top levels of the trained tree |
| `permutation_importance_all_models(...)` | Permutation importance (ROC-AUC drop) on the 17 raw features for every model, heatmap + CSV |
| `run_ablation(...)` | Retrain everything without PageValues, compare scores and top features |
| `write_tree_vs_xgboost_comparison(...)` | Performance vs interpretability write-up with this run's numbers |
| `plot_partial_dependence(models, model_names, train_features)` | Partial dependence of the probability on PageValues, Month and ExitRates
| `describe_decision_path(tree_pipeline, session)` | The plain-English rules one session followed (used by the app) |

## `predator/threshold.py`

Business assumptions at the top: `AVERAGE_ORDER_PROFIT`, `OFFER_COST`, `OFFER_CONVERSION_BOOST`.

| Function | What it does |
|---|---|
| `profit_per_outcome()` | Profit for a TP and an FP (no offer means no cost and no extra profit) |
| `calculate_profit(true_target, probabilities, threshold)` | Total profit and outcome counts at one threshold |
| `build_threshold_curve(...)` | Profit, precision, recall, F1 for thresholds 0.01 to 0.99 |
| `find_best_thresholds(curve)` | Best-F1 and best-profit thresholds |
| `tune_thresholds(...)` | Chooses thresholds on out-of-fold training data, compares 0.5 / best F1 / best profit on test |
| `plot_profit_curves(...)` | Profit and F1 against the threshold, per model |
| `break_even_probability(...)` | The probability above which an offer pays off, for calibrated probabilities |
| `find_best_profit_threshold(...)` | Most profitable threshold for any assumptions (used by the app) |
| `run_sensitivity_analysis(...)` | Best threshold for 36 offer-cost and boost combinations, heatmap + CSV |

## `predator/significance.py`

| Function | What it does |
|---|---|
| `bootstrap_confidence_intervals(test_target, probabilities)` | 95% intervals for F1 and ROC-AUC from 1,000 resamples |
| `mcnemar_test(test_target, predictions_a, predictions_b)` | McNemar's test with continuity correction; p-value via `math.erfc` |
| `run_significance_analysis(...)` | Intervals for every model and McNemar for chosen pairs; saves both CSVs |

## `predator/curves.py`

| Function | What it does |
|---|---|
| `plot_learning_curves(models, train_features, train_target)` | Training and cross-validated F1 against training size for the Decision Tree and KNN |
| `plot_validation_curves(models, train_features, train_target)` | F1 against `max_depth` (tree) and `n_neighbors` (KNN) |

## `predator/calibration.py`

| Function | What it does |
|---|---|
| `calibrate_model(pipeline, train_features, train_target)` | Isotonic `CalibratedClassifierCV` on the training folds |
| `start_reliability_plot`, `draw_reliability_line`, `finish_reliability_plot` | Predicted probability against the real purchase rate, with Brier scores |
| `run_calibration_analysis(...)` | Brier, ROC-AUC and break-even profit before and after calibration |

## `predator/errors.py`

| Function | What it does |
|---|---|
| `label_prediction_groups(...)` | Tags each test session as caught buyer, missed buyer, false alarm or correct non-buyer |
| `summarise_numerical_features(sessions)` | Feature means per group |
| `summarise_categorical_feature(sessions, column)` | Category shares per group |
| `plot_error_analysis(...)`, `plot_probability_histogram(...)` | The error plots |
| `write_error_findings(...)` | Plain-English findings with this run's numbers |
| `run_error_analysis(...)` | Runs all of the above |

## `predator/predict.py`

| Function | What it does |
|---|---|
| `prepare_session(values)` | Dictionary of 17 features to a one-row DataFrame with the training types; names missing features |
| `load_session_from_json(path)` | Reads a session JSON file |
| `predict_session(pipeline, session, threshold)` | Label, probability, threshold decision |
| `load_model_by_name(name, model_info)` | Loads one saved pipeline |
| `main()` | The command line: `python -m predator.predict FILE [--model NAME]` |

## `predator/hunt.py`

The app opens on a small shop. When the visitor leaves it, the page sends the list of pages and seconds, and this file judges it.

| Function | What it does |
|---|---|
| `make_page(...)` | One shop page: its type and its preset page value, bounce rate and exit rate |
| `clean_visits(value)` | Keeps only valid pages and times from what the browser sent |
| `make_session(visits, ...)` | Turns the visit into the 17 features. One real second counts as ten |
| `trace_path(tree_pipeline, session)` | The questions the Decision Tree asked, with the probability before and after each |
| `biggest_clues(clues)` | The three features that moved the probability most |
| `find_escape(...)` | The first single change that flips the verdict |
| `judge_visits(...)` | Runs all of the above, plus the probability after each click and the answer of all five models |

## Other files

| File | Purpose |
|---|---|
| `main.py` | Runs the whole pipeline; `build_model_info()` collects what the app needs |
| `hunt_page/` | The page of the hunt: `hunt.js` counts the seconds and tells the story, `eye.js` and `grain.js` draw the eye and the objects |
| `assets/` | Logo and tab icon |
| `app.py` | Streamlit demo: the hunt, then the evidence room with a prediction page (inputs, probability bar, decision, importance, decision path) and comparison page |
| `examples/*.json` | Two real test-set sessions (a buyer and a browser) for the CLI and the app |
| `tests/` | pytest: data loads, pipelines fit, prediction output is valid, profit and threshold logic |
| `scripts/build_notebooks.py` | Builds both notebooks from one story; the Kaggle one gets the package source inline |
| `pyproject.toml`, `uv.lock` | Dependencies (latest versions, locked), pytest and ruff settings |
| `.github/workflows/ci.yml` | On every push: lint, format check, download the dataset, run the tests |
| `notebooks/predator_walkthrough.ipynb` | Walkthrough that imports the package |
| `kaggle/predator-kaggle.ipynb` | Self-contained Kaggle version |

## Changing the code

After editing anything in `predator/`, rebuild the notebooks so the Kaggle copy matches: `python scripts/build_notebooks.py`. Then `ruff check .`, `pytest -q` and `python main.py`.
