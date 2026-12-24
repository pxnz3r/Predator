# Runs the whole project from start to end: python main.py

import sys
import warnings

from predator import calibration, curves, data, errors, evaluate, explain, significance, threshold, train
from predator.models import DECISION_TREE, KNN_UNDERSAMPLED, MODEL_FILE_NAMES, XGBOOST
from predator.predict import prepare_session

# Hide library warnings so the output is easier to read
warnings.filterwarnings("ignore")


# Collect the information that the app and predict.py need
def build_model_info(best_model_name, thresholds, train_features, scores, importance, training_results):
    default_values = {}
    feature_ranges = {}
    category_options = {}

    # For numbers save the middle value, the smallest and the largest
    for column in data.NUMERICAL_FEATURES:
        values = train_features[column]
        default_values[column] = float(values.median())
        feature_ranges[column] = [float(values.min()), float(values.max())]

    # For categories save the most common value and all the options
    # tolist() gives normal Python values, which JSON can save
    for column in data.CATEGORICAL_FEATURES:
        values = train_features[column]
        default_values[column] = values.mode().tolist()[0]
        category_options[column] = sorted(values.unique().tolist())

    best_params = {}
    for model_name in training_results:
        best_params[model_name] = training_results[model_name]["best_params"]

    return {
        "best_model": best_model_name,
        "model_files": MODEL_FILE_NAMES,
        "thresholds": thresholds,
        "business_assumptions": {
            "AVERAGE_ORDER_PROFIT": threshold.AVERAGE_ORDER_PROFIT,
            "OFFER_COST": threshold.OFFER_COST,
            "OFFER_CONVERSION_BOOST": threshold.OFFER_CONVERSION_BOOST,
        },
        "numerical_features": data.NUMERICAL_FEATURES,
        "categorical_features": data.CATEGORICAL_FEATURES,
        "default_values": default_values,
        "feature_ranges": feature_ranges,
        "category_options": category_options,
        "best_params": best_params,
        "permutation_importance": importance.round(5).to_dict(),
        "test_metrics": scores.to_dict(orient="records"),
    }


def main():
    print("\nStep 1: Load and explore the data")
    try:
        dataset = data.load_dataset()
    except FileNotFoundError as error:
        print(error)
        return 1
    data.validate_dataset(dataset)
    data.run_eda(dataset)

    print("\nStep 2: Split the data into training and test sets")
    train_features, test_features, train_target, test_target = data.split_data(dataset)

    print("\nStep 3: Tune and train the models")
    training_results = train.train_all_models(train_features, train_target)
    models = {}
    for model_name in training_results:
        models[model_name] = training_results[model_name]["pipeline"]

    print("\nStep 4: Score the models on the test set")
    scores = evaluate.build_comparison_table(models, training_results, test_features, test_target)
    print(scores.to_string(index=False))
    best_model_name = evaluate.choose_best_model(scores)
    evaluate.plot_roc_curves(models, test_features, test_target)
    evaluate.plot_confusion_matrices(models, test_features, test_target)
    evaluate.plot_metric_comparison(scores)
    evaluate.evaluate_slices(models, [DECISION_TREE, XGBOOST], test_features, test_target)

    print("\nStep 5: Check if the differences are real")
    pairs = [(DECISION_TREE, XGBOOST), (DECISION_TREE, KNN_UNDERSAMPLED)]
    intervals, mcnemar = significance.run_significance_analysis(
        models, scores, test_features, test_target, pairs
    )
    print(intervals.to_string(index=False))
    print(mcnemar.to_string(index=False))

    print("\nStep 6: Check for overfitting and underfitting")
    curves.plot_learning_curves(models, train_features, train_target)
    curves.plot_validation_curves(models, train_features, train_target)

    print("\nStep 7: Find the most important features")
    explain.plot_tree_feature_importance(models[DECISION_TREE])
    explain.plot_top_of_tree(models[DECISION_TREE])
    importance = explain.permutation_importance_all_models(models, test_features, test_target)
    explain.write_tree_vs_xgboost_comparison(scores, models, importance)
    explain.plot_partial_dependence(models, [DECISION_TREE, XGBOOST], train_features)

    print("\nStep 8: Train again without PageValues")
    ablation = explain.run_ablation(
        train_features, train_target, test_features, test_target, scores, importance
    )
    print(ablation["metrics"].to_string(index=False))

    print("\nStep 9: Check the probabilities")
    calibration_table = calibration.run_calibration_analysis(
        models, [DECISION_TREE, XGBOOST], train_features, train_target, test_features, test_target
    )
    print(calibration_table.to_string(index=False))

    print("\nStep 10: Pick the most profitable threshold")
    threshold_table, thresholds, training_curves = threshold.tune_thresholds(
        models, training_results, train_target, test_features, test_target
    )
    print(threshold_table.to_string(index=False))
    threshold.plot_profit_curves(training_curves, thresholds)
    threshold.run_sensitivity_analysis(training_results, train_target, [DECISION_TREE, XGBOOST])

    print("\nStep 11: Look at the mistakes of the best model")
    best_threshold = thresholds[best_model_name]["best_profit"]
    sessions = errors.run_error_analysis(
        models[best_model_name], best_model_name, test_features, test_target, best_threshold
    )
    print(sessions["group"].value_counts())

    print("\nStep 12: Save the models")
    train.save_models(training_results)
    train.save_out_of_fold_probabilities(training_results, train_target)
    train.save_model_info(
        build_model_info(best_model_name, thresholds, train_features, scores, importance, training_results)
    )

    print("\nStep 13: Predict a new session")
    new_data = {
        "Administrative": 1,
        "Administrative_Duration": 81.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 15,
        "ProductRelated_Duration": 914.5,
        "BounceRates": 0.0,
        "ExitRates": 0.014,
        "PageValues": 56.58,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 2,
        "TrafficType": 11,
        "VisitorType": "Returning_Visitor",
        "Weekend": True,
    }
    prediction = models[DECISION_TREE].predict(prepare_session(new_data))
    print("Prediction (1 = purchase):", prediction[0])

    print("\nDone. The plots are in outputs/figures. Next: streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
