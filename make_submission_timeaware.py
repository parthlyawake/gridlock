"""Build the time-aware stacked submission that matched the best hidden score.

This runner:
  1. Reads train.csv and test.csv
  2. Rebuilds the submission features for both splits
  3. Uses GroupKFold by day to create out-of-fold base predictions
  4. Trains a Ridge meta-model on the OOF predictions
  5. Writes submission_timeaware_stack.csv

Usage:
    python make_submission_timeaware.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from experiments.logger import log_experiment, log_prediction_artifact
from make_submission import _build_features

TRAIN_FILE = Path("train.csv")
TEST_FILE = Path("test.csv")
DEFAULT_OUTPUT_FILE = Path("submission_timeaware_stack.csv")

FEATURE_SET_VERSION = "v2_timeaware_stack"
FEATURE_PIPELINE_NAME = "time_aware_groupkfold_stack"
FEATURE_PIPELINE_NOTES = (
    "GroupKFold-by-day stack over tuned XGBoost, LightGBM, and CatBoost "
    "with a Ridge meta-model"
)

XGB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.02,
    "max_depth": 4,
    "subsample": 0.6,
    "colsample_bytree": 0.6,
    "min_child_weight": 5,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",
    "eval_metric": "mae",
}

LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.01,
    "num_leaves": 127,
    "max_depth": 10,
    "min_child_samples": 10,
    "subsample": 1.0,
    "colsample_bytree": 0.7,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "random_state": 42,
    "n_jobs": -1,
}

CATBOOST_PARAMS = {
    "iterations": 500,
    "learning_rate": 0.03,
    "depth": 10,
    "l2_leaf_reg": 10,
    "random_strength": 2,
    "random_seed": 42,
    "allow_writing_files": False,
    "loss_function": "MAE",
    "verbose": False,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the time-aware stacked submission.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()

    if not TRAIN_FILE.exists():
        raise FileNotFoundError("train.csv is missing")
    if not TEST_FILE.exists():
        raise FileNotFoundError("test.csv is missing")

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    train_features, test_features = _build_features(train, test)
    feature_cols = [column for column in train_features.columns if column not in {"Index", "demand"}]

    X_train = train_features[feature_cols].copy()
    y_train = train_features["demand"].copy()
    X_test = test_features[feature_cols].copy()
    groups = train["day"].to_numpy()

    X_train, X_test = _align_missing_values(X_train, X_test)

    start_time = time.perf_counter()
    oof_base_predictions, test_base_predictions = _build_time_aware_stack(X_train, y_train, X_test, groups)

    meta_model = Ridge(alpha=1.0)
    meta_model.fit(oof_base_predictions, y_train)

    oof_predictions = meta_model.predict(oof_base_predictions)
    test_predictions = np.clip(meta_model.predict(test_base_predictions), 0.0, None)
    train_time_seconds = time.perf_counter() - start_time

    mae = mean_absolute_error(y_train, oof_predictions)
    rmse = float(np.sqrt(mean_squared_error(y_train, oof_predictions)))
    r2 = float(r2_score(y_train, oof_predictions))
    within_0_05_accuracy = float((np.abs(y_train - oof_predictions) <= 0.05).mean())
    within_0_1_accuracy = float((np.abs(y_train - oof_predictions) <= 0.1).mean())

    submission = pd.DataFrame({"Index": test_features["Index"], "demand": test_predictions})
    submission.to_csv(args.output, index=False)
    print(f"Wrote {args.output} with {len(submission)} rows")
    print("OOF MAE:", mae)
    print("OOF RMSE:", rmse)
    print("OOF R2:", r2)
    print("Within 0.05 accuracy:", within_0_05_accuracy)
    print("Within 0.1 accuracy:", within_0_1_accuracy)

    dataset_info = {
        "train_file": TRAIN_FILE.name,
        "validation_file": TEST_FILE.name,
        "train_rows": len(train_features),
        "validation_rows": len(test_features),
        "num_features": X_train.shape[1],
        "feature_columns": feature_cols,
        "group_count": int(pd.Series(groups).nunique()),
    }

    experiment_id = log_experiment(
        model_name="TimeAwareStack",
        metrics={
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "within_0_05_accuracy": within_0_05_accuracy,
            "within_0_1_accuracy": within_0_1_accuracy,
        },
        hyperparameters={
            "xgb_params": XGB_PARAMS,
            "lgbm_params": LGBM_PARAMS,
            "catboost_params": CATBOOST_PARAMS,
            "meta_model": "Ridge(alpha=1.0)",
            "group_split": "day",
            "n_groups": int(pd.Series(groups).nunique()),
        },
        dataset_info=dataset_info,
        feature_set_version=FEATURE_SET_VERSION,
        feature_pipeline_name=FEATURE_PIPELINE_NAME,
        feature_pipeline_notes=FEATURE_PIPELINE_NOTES,
        train_time_seconds=train_time_seconds,
        prediction_info={
            "prediction_file_name": str(args.output),
            "model_used": "TimeAwareStack",
            "local_validation_mae": mae,
        },
    )

    log_prediction_artifact(
        prediction_file_name=str(args.output),
        model_used="TimeAwareStack",
        feature_set_version=FEATURE_SET_VERSION,
        local_validation_mae=mae,
        experiment_id=experiment_id,
    )


def _align_missing_values(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_fill = X_train.median(numeric_only=True)
    X_train = X_train.fillna(train_fill)
    X_test = X_test.fillna(train_fill)
    return X_train, X_test


def _build_time_aware_stack(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    base_model_factories = [
        ("xgb", lambda: XGBRegressor(**XGB_PARAMS)),
        ("lgbm", lambda: LGBMRegressor(**LGBM_PARAMS)),
        ("catboost", lambda: CatBoostRegressor(**CATBOOST_PARAMS)),
    ]

    n_models = len(base_model_factories)
    oof_base_predictions = np.zeros((len(X_train), n_models), dtype=float)
    test_base_predictions = np.zeros((len(X_test), n_models), dtype=float)

    unique_groups = pd.Series(groups).nunique()
    n_splits = min(5, unique_groups)
    if n_splits < 2:
        raise ValueError("Need at least two day groups for GroupKFold.")

    splitter = GroupKFold(n_splits=n_splits)
    for fold_index, (train_index, valid_index) in enumerate(splitter.split(X_train, y_train, groups), start=1):
        X_fold_train = X_train.iloc[train_index]
        y_fold_train = y_train.iloc[train_index]
        X_fold_valid = X_train.iloc[valid_index]

        fold_test_predictions = []
        for model_index, (_, factory) in enumerate(base_model_factories):
            model = factory()
            model.fit(X_fold_train, y_fold_train)
            oof_base_predictions[valid_index, model_index] = model.predict(X_fold_valid)
            fold_test_predictions.append(model.predict(X_test))

        test_base_predictions += np.column_stack(fold_test_predictions) / n_splits
        print(f"Completed fold {fold_index}/{n_splits}")

    return oof_base_predictions, test_base_predictions


if __name__ == "__main__":
    main()
