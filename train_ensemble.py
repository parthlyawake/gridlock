from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from experiments.logger import log_experiment

TRAIN_FILE = "train_features_v2.csv"
VALIDATION_FILE = "val_features_v2.csv"
FEATURE_SET_VERSION = "v2_ensemble"

XGB_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "max_depth": 35,
    "subsample": 0.3,
    "colsample_bytree": 0.3,
    "min_child_weight": 1,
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
    train = pd.read_csv(TRAIN_FILE)
    val = pd.read_csv(VALIDATION_FILE)

    X_train = train.drop(columns=["Index", "demand"])
    y_train = train["demand"]
    X_val = val.drop(columns=["Index", "demand"])
    y_val = val["demand"]

    start_time = time.perf_counter()
    xgb_model = XGBRegressor(**XGB_PARAMS)
    lgbm_model = LGBMRegressor(**LGBM_PARAMS)
    catboost_model = CatBoostRegressor(**CATBOOST_PARAMS)

    xgb_model.fit(X_train, y_train)
    lgbm_model.fit(X_train, y_train)
    catboost_model.fit(X_train, y_train)

    xgb_preds = xgb_model.predict(X_val)
    lgbm_preds = lgbm_model.predict(X_val)
    catboost_preds = catboost_model.predict(X_val)

    best = _search_best_blend(y_val, xgb_preds, lgbm_preds, catboost_preds)
    train_time_seconds = time.perf_counter() - start_time

    blended_preds = best["predictions"]
    mae = mean_absolute_error(y_val, blended_preds)
    rmse = float(np.sqrt(mean_squared_error(y_val, blended_preds)))
    r2 = float(r2_score(y_val, blended_preds))
    within_0_1_accuracy = float((np.abs(y_val - blended_preds) <= 0.1).mean())
    within_005_accuracy = float((np.abs(y_val - blended_preds) <= 0.05).mean())

    print("Best ensemble weights:", best["weights"])
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Within 0.1 accuracy:", within_0_1_accuracy)
    print("Within 0.05 accuracy:", within_005_accuracy)

    dataset_info = {
        "train_file": TRAIN_FILE,
        "validation_file": VALIDATION_FILE,
        "train_rows": len(train),
        "validation_rows": len(val),
        "num_features": X_train.shape[1],
        "feature_columns": list(X_train.columns),
    }

    log_experiment(
        model_name="Ensemble",
        metrics={
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "within_0_1_accuracy": within_0_1_accuracy,
            "within_0_05_accuracy": within_005_accuracy,
        },
        hyperparameters={
            "blend_weights": best["weights"],
            "xgb_params": XGB_PARAMS,
            "lgbm_params": LGBM_PARAMS,
            "catboost_params": CATBOOST_PARAMS,
        },
        dataset_info=dataset_info,
        feature_set_version=FEATURE_SET_VERSION,
        feature_pipeline_name="ensemble_blend",
        feature_pipeline_notes="Weighted blend of tuned XGBoost, LightGBM, and CatBoost models",
        train_time_seconds=train_time_seconds,
    )


def _search_best_blend(
    y_val: pd.Series,
    xgb_preds: np.ndarray,
    lgbm_preds: np.ndarray,
    catboost_preds: np.ndarray,
) -> dict[str, object]:
    best_mae = float("inf")
    best_weights = None
    best_predictions = None

    grid = [i / 10 for i in range(11)]
    for xgb_weight in grid:
        for lgbm_weight in grid:
            catboost_weight = 1.0 - xgb_weight - lgbm_weight
            if catboost_weight < 0 or catboost_weight > 1:
                continue
            weights = (xgb_weight, lgbm_weight, catboost_weight)
            blended = (
                weights[0] * xgb_preds
                + weights[1] * lgbm_preds
                + weights[2] * catboost_preds
            )
            mae = mean_absolute_error(y_val, blended)
            if mae < best_mae:
                best_mae = mae
                best_weights = weights
                best_predictions = blended

    assert best_weights is not None
    assert best_predictions is not None
    return {"weights": best_weights, "predictions": best_predictions}


if __name__ == "__main__":
    main()