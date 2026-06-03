"""Tune XGBoost, LightGBM, and CatBoost on the existing validation split.

This script searches a compact randomized grid for each model family, prints the
best validation MAE found, and logs the winning configuration to the experiment
tracker.

Usage:
    python tune_models.py
    python tune_models.py --trials 8 --model xgb
"""

from __future__ import annotations

import argparse
import itertools
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from experiments.logger import log_experiment

TRAIN_FILE = "train_features_v2.csv"
VALIDATION_FILE = "val_features_v2.csv"
FEATURE_SET_VERSION = "v2_tuned"
FEATURE_PIPELINE_NAME = "feature_engineering.py"
FEATURE_PIPELINE_NOTES = "validation-split hyperparameter tuning on the existing v2 feature set"

RANDOM_SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the training models on the validation split.")
    parser.add_argument(
        "--model",
        choices=["xgb", "lgbm", "catboost", "all"],
        default="all",
        help="Which model family to tune.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="How many randomized parameter sets to evaluate per model.",
    )
    args = parser.parse_args()

    train, val = _load_data()
    X_train = train.drop(columns=["Index", "demand"])
    y_train = train["demand"]
    X_val = val.drop(columns=["Index", "demand"])
    y_val = val["demand"]

    model_order = ["xgb", "lgbm", "catboost"] if args.model == "all" else [args.model]
    for model_key in model_order:
        best = _tune_model(model_key, X_train, y_train, X_val, y_val, args.trials)
        _print_best(best)
        _log_best(best, train, val, X_train)


def _load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = Path(TRAIN_FILE)
    val_path = Path(VALIDATION_FILE)
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Missing feature files. Run feature_engineering.py first to create train_features_v2.csv and val_features_v2.csv."
        )
    return pd.read_csv(train_path), pd.read_csv(val_path)


def _tune_model(
    model_key: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    trials: int,
) -> dict[str, object]:
    rng = random.Random(RANDOM_SEED)
    search_space = _search_space(model_key)
    param_sets = _sample_parameter_sets(search_space, trials, rng)

    best: dict[str, object] | None = None
    print(f"\nTuning {model_key} over {len(param_sets)} trials")
    for index, params in enumerate(param_sets, start=1):
        start_time = time.perf_counter()
        model = _build_model(model_key, params)
        _fit_model(model_key, model, X_train, y_train, X_val, y_val)
        train_time_seconds = time.perf_counter() - start_time

        predictions = model.predict(X_val)
        mae = float(mean_absolute_error(y_val, predictions))
        rmse = float(np.sqrt(np.mean((y_val - predictions) ** 2)))

        trial = {
            "model_key": model_key,
            "params": params,
            "mae": mae,
            "rmse": rmse,
            "train_time_seconds": train_time_seconds,
        }
        print(
            f"  trial {index:02d}/{len(param_sets)} | MAE={mae:.6f} | RMSE={rmse:.6f} | "
            f"time={train_time_seconds:.1f}s | {params}"
        )

        if best is None or mae < best["mae"]:
            best = trial

    assert best is not None
    return best


def _build_model(model_key: str, params: dict[str, object]):
    if model_key == "xgb":
        return XGBRegressor(
            **params,
            objective="reg:squarederror",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="mae",
        )
    if model_key == "lgbm":
        return LGBMRegressor(
            **params,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    if model_key == "catboost":
        return CatBoostRegressor(
            **params,
            loss_function="MAE",
            random_seed=RANDOM_SEED,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(f"Unsupported model key: {model_key}")


def _fit_model(
    model_key: str,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> None:
    if model_key == "xgb":
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return

    if model_key == "lgbm":
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="mae",
            callbacks=[early_stopping(50, verbose=False)],
        )
        return

    if model_key == "catboost":
        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            use_best_model=True,
            verbose=False,
        )
        return

    raise ValueError(f"Unsupported model key: {model_key}")


def _search_space(model_key: str) -> dict[str, list[object]]:
    if model_key == "xgb":
        return {
            "n_estimators": [300, 500, 800],
            "learning_rate": [0.02, 0.03, 0.05],
            "max_depth": [4, 6, 8, 10],
            "subsample": [0.6, 0.8],
            "colsample_bytree": [0.6, 0.8],
            "min_child_weight": [1, 5],
            "reg_alpha": [0.0, 0.1],
            "reg_lambda": [1.0, 5.0],
        }

    if model_key == "lgbm":
        return {
            "n_estimators": [300, 500, 800],
            "learning_rate": [0.01, 0.03, 0.05],
            "num_leaves": [31, 63, 127],
            "max_depth": [-1, 6, 10],
            "min_child_samples": [10, 20, 40],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "reg_alpha": [0.0, 0.1],
            "reg_lambda": [0.0, 1.0],
        }

    if model_key == "catboost":
        return {
            "iterations": [300, 500, 800],
            "learning_rate": [0.01, 0.03, 0.05],
            "depth": [6, 8, 10],
            "l2_leaf_reg": [3, 5, 10],
            "random_strength": [1, 2],
        }

    raise ValueError(f"Unsupported model key: {model_key}")


def _sample_parameter_sets(
    search_space: dict[str, list[object]],
    trials: int,
    rng: random.Random,
) -> list[dict[str, object]]:
    keys = list(search_space.keys())
    combinations = list(itertools.product(*(search_space[key] for key in keys)))
    rng.shuffle(combinations)
    sampled = combinations[: max(1, trials)]
    return [dict(zip(keys, values)) for values in sampled]


def _print_best(best: dict[str, object]) -> None:
    print(
        f"\nBest {best['model_key']} run: MAE={best['mae']:.6f}, RMSE={best['rmse']:.6f}, "
        f"time={best['train_time_seconds']:.1f}s"
    )
    print(best["params"])


def _log_best(
    best: dict[str, object],
    train: pd.DataFrame,
    val: pd.DataFrame,
    X_train: pd.DataFrame,
) -> None:
    model_name_map = {"xgb": "XGBoost", "lgbm": "LightGBM", "catboost": "CatBoost"}
    dataset_info = {
        "train_file": TRAIN_FILE,
        "validation_file": VALIDATION_FILE,
        "train_rows": len(train),
        "validation_rows": len(val),
        "num_features": X_train.shape[1],
        "feature_columns": list(X_train.columns),
    }

    log_experiment(
        model_name=model_name_map[best["model_key"]],
        metrics={"mae": best["mae"], "rmse": best["rmse"]},
        hyperparameters=best["params"],
        dataset_info=dataset_info,
        feature_set_version=FEATURE_SET_VERSION,
        feature_pipeline_name=FEATURE_PIPELINE_NAME,
        feature_pipeline_notes=FEATURE_PIPELINE_NOTES,
        train_time_seconds=best["train_time_seconds"],
    )


if __name__ == "__main__":
    main()