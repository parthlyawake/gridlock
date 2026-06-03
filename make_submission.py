"""Build a final submission file for the hidden test set.

This script is intended for the real hackathon submission stage:
  1. Read train.csv and test.csv
  2. Build the same feature set for both, using train history only
  3. Train on all labeled data instead of holding out a validation day
    4. Blend a regularized LightGBM and XGBoost model to reduce variance on the hidden test
    5. Write submission_blend.csv with the required prediction column

Usage:
    python make_submission.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geohash2
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

TRAIN_FILE = Path("train.csv")
TEST_FILE = Path("test.csv")
OUTPUT_FILE = Path("submission_blend.csv")

DAY_ONE_WEEKDAY = 0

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

LGBM_WEIGHT = 0.8
XGB_WEIGHT = 0.2


def main() -> None:
    if not TRAIN_FILE.exists():
        raise FileNotFoundError("train.csv is missing")
    if not TEST_FILE.exists():
        raise FileNotFoundError("test.csv is missing")

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    train_features, test_features = _build_features(train, test)

    feature_cols = [column for column in train_features.columns if column not in {"Index", "demand"}]
    X_train = train_features[feature_cols]
    y_train = train_features["demand"]
    X_test = test_features[feature_cols]

    predictions = _ensemble_predict(X_train, y_train, X_test)
    predictions = np.clip(predictions, 0.0, None)

    submission = pd.DataFrame({"Index": test_features["Index"], "demand": predictions})
    submission.to_csv(OUTPUT_FILE, index=False)
    print(f"Wrote {OUTPUT_FILE} with {len(submission)} rows")


def _build_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    test = test.copy()

    for frame in [train, test]:
        frame[["hour", "minute"]] = frame["timestamp"].str.split(":", expand=True).astype(int)
        frame["slot"] = frame["hour"] * 4 + frame["minute"] // 15
        frame["day_of_week"] = (frame["day"] - 1 + DAY_ONE_WEEKDAY) % 7
        frame["abs_slot"] = (frame["day"] - train["day"].min()) * 96 + frame["slot"]
        frame["geo_prefix"] = frame["geohash"].str[:4]

    train["__is_train__"] = 1
    test["__is_train__"] = 0
    test["demand"] = np.nan

    combined = pd.concat([train, test], ignore_index=True, sort=False)
    combined = combined.sort_values(["geohash", "abs_slot", "__is_train__"], ascending=[True, True, False]).reset_index(drop=True)

    global_mean = float(train["demand"].mean())

    weather_map = {"Sunny": 0, "Foggy": 1, "Rainy": 2, "Snowy": 3}
    weather_median = float(pd.Series(weather_map).median())
    for frame in [train, test, combined]:
        frame["weather_severity"] = frame["Weather"].map(weather_map).fillna(weather_median)
        frame["bad_weather"] = frame["Weather"].isin(["Rainy", "Snowy"]).astype(int)

    combined["lag1_demand"] = combined.groupby("geohash")["demand"].shift(1)
    combined["lag4_demand"] = combined.groupby("geohash")["demand"].shift(4)
    combined["rolling_mean_4"] = combined.groupby("geohash")["demand"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    combined["rolling_std_4"] = combined.groupby("geohash")["demand"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).std()).fillna(0)

    train_geo_mean = train.groupby("geohash")["demand"].mean()
    for col in ["lag1_demand", "lag4_demand", "rolling_mean_4"]:
        combined[col] = combined[col].fillna(combined["geohash"].map(train_geo_mean)).fillna(global_mean)

    def apply_target_enc(group_cols: list[str], target_col: str, enc_name: str, fallback: float) -> None:
        enc = train.groupby(group_cols)[target_col].mean().rename(enc_name)
        combined[enc_name] = combined.set_index(group_cols).index.map(enc).values
        combined[enc_name] = combined[enc_name].fillna(fallback)

    apply_target_enc(["geohash", "slot"], "demand", "geo_slot_target_enc", global_mean)
    apply_target_enc(["geohash", "day_of_week"], "demand", "geo_dow_target_enc", global_mean)

    for frame in [combined]:
        frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24)
        frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24)
        frame["slot_sin"] = np.sin(2 * np.pi * frame["slot"] / 96)
        frame["slot_cos"] = np.cos(2 * np.pi * frame["slot"] / 96)
        frame["is_rush_hour"] = (((frame["slot"] >= 28) & (frame["slot"] <= 35)) | ((frame["slot"] >= 68) & (frame["slot"] <= 75))).astype(int)
        frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
        frame["time_of_day"] = pd.cut(frame["hour"], bins=[-1, 5, 11, 16, 23], labels=[0, 1, 2, 3]).astype(float).astype(int)

    zone_mean = train.groupby("geo_prefix")["demand"].mean().rename("zone_mean_demand")
    combined["zone_mean_demand"] = combined["geo_prefix"].map(zone_mean).fillna(global_mean)

    all_geohashes = combined["geohash"].unique()
    geo_latlon = {gh: _decode_geohash(gh) for gh in all_geohashes}
    combined["lat"] = combined["geohash"].map(lambda g: geo_latlon[g][0])
    combined["lon"] = combined["geohash"].map(lambda g: geo_latlon[g][1])

    temp_bins = [-np.inf, 0, 10, 20, 30, np.inf]
    temp_labels = [0, 1, 2, 3, 4]
    train_temp_mode = float(pd.cut(train["Temperature"], bins=temp_bins, labels=temp_labels).mode()[0])
    combined["temp_bin"] = pd.cut(combined["Temperature"], bins=temp_bins, labels=temp_labels).astype(float).fillna(train_temp_mode)

    combined["rush_x_bad_weather"] = combined["is_rush_hour"] * combined["bad_weather"]
    combined["cold_snow"] = ((combined["Temperature"] < 5) & (combined["Weather"] == "Snowy")).fillna(False).astype(int)
    apply_target_enc(["geohash", "weather_severity"], "demand", "geo_weather_target_enc", global_mean)
    combined["road_capacity"] = np.where(combined["LargeVehicles"] == "Allowed", combined["NumberofLanes"] * 1.5, combined["NumberofLanes"])

    feature_cols = [
        "geo_slot_target_enc",
        "geo_dow_target_enc",
        "lag1_demand",
        "lag4_demand",
        "rolling_mean_4",
        "hour_sin",
        "hour_cos",
        "slot_sin",
        "slot_cos",
        "is_rush_hour",
        "is_weekend",
        "time_of_day",
        "zone_mean_demand",
        "lat",
        "lon",
        "weather_severity",
        "bad_weather",
        "temp_bin",
        "rush_x_bad_weather",
        "cold_snow",
        "geo_weather_target_enc",
        "road_capacity",
        "rolling_std_4",
    ]

    output_cols = ["Index", "demand"] + feature_cols
    train_features = combined.loc[combined["__is_train__"] == 1, output_cols].copy()
    test_features = combined.loc[combined["__is_train__"] == 0, ["Index"] + feature_cols].copy()
    test_features["demand"] = np.nan
    return train_features, test_features[output_cols]


def _ensemble_predict(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    lgbm_model = LGBMRegressor(**LGBM_PARAMS)
    xgb_model = XGBRegressor(**XGB_PARAMS)

    lgbm_model.fit(X_train, y_train)
    xgb_model.fit(X_train, y_train)

    lgbm_predictions = lgbm_model.predict(X_test)
    xgb_predictions = xgb_model.predict(X_test)
    return LGBM_WEIGHT * lgbm_predictions + XGB_WEIGHT * xgb_predictions


def _decode_geohash(gh: str) -> tuple[float, float]:
    try:
        lat, lon, _, _ = geohash2.decode_exactly(gh)
        return float(lat), float(lon)
    except Exception:
        return np.nan, np.nan


if __name__ == "__main__":
    main()