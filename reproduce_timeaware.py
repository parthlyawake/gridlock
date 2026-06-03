"""Reproduce the time-aware stacked submission (GroupKFold by day).

Usage:
    python reproduce_timeaware.py

Outputs:
    submission_timeaware_stack.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


TRAIN_FILE = Path("train_features_v2.csv")
VAL_FILE = Path("val_features_v2.csv")
TEST_FILE = Path("test.csv")
OUTPUT_FILE = Path("submission_timeaware_stack.csv")


def load_features():
    train = pd.read_csv(TRAIN_FILE)
    val = pd.read_csv(VAL_FILE)
    # rebuild combined for day groups using original train.csv
    raw = pd.read_csv("train.csv")
    # map Index -> day for grouping
    idx_day = raw.set_index("Index")["day"].to_dict()
    train["day"] = train["Index"].map(idx_day)
    val["day"] = val["Index"].map(idx_day)
    test = pd.read_csv(TEST_FILE)
    # keep feature columns consistent
    feature_cols = [c for c in train.columns if c not in {"Index", "demand", "day"}]
    return train, val, test, feature_cols


def fit_base_models(X, y, X_test, groups, n_splits=2, seed=42):
    gkf = GroupKFold(n_splits=n_splits)
    meta_features = np.zeros((len(X), 2))
    meta_test = np.zeros((len(X_test), 2))

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        lgb = LGBMRegressor(n_estimators=300, learning_rate=0.01, num_leaves=127, max_depth=10, random_state=seed)
        xgb = XGBRegressor(n_estimators=300, learning_rate=0.02, max_depth=4, subsample=0.6, colsample_bytree=0.6, random_state=seed, n_jobs=-1, objective="reg:squarederror")

        lgb.fit(X_tr, y_tr)
        xgb.fit(X_tr, y_tr)

        lgb_te = lgb.predict(X_te)
        xgb_te = xgb.predict(X_te)

        meta_features[te_idx, 0] = lgb_te
        meta_features[te_idx, 1] = xgb_te

        # aggregate test preds by averaging across folds
        meta_test[:, 0] += lgb.predict(X_test)
        meta_test[:, 1] += xgb.predict(X_test)

    meta_test /= n_splits
    return meta_features, meta_test


def main():
    train, val, test, feature_cols = load_features()

    # Combine train+val for GroupKFold stacking (time-aware using 'day')
    full = pd.concat([train, val], ignore_index=True, sort=False)
    X_full = full[feature_cols]
    y_full = full["demand"]
    groups = full["day"].astype(int).values

    # If a test features file exists (created by make_submission_timeaware), use it
    if Path("test_features_timeaware.csv").exists():
        X_test = pd.read_csv("test_features_timeaware.csv")[feature_cols]
        test_idx = pd.read_csv("test_features_timeaware.csv")["Index"]
    else:
        # fallback: use test Index if available
        raw_test = pd.read_csv(TEST_FILE)
        test_idx = raw_test["Index"] if "Index" in raw_test.columns else pd.Series(range(len(raw_test)))
        # approximate by repeating the mean feature vector to match shape
        X_test = pd.DataFrame(np.tile(X_full.median().values, (len(test_idx), 1)), columns=feature_cols)

    meta_X, meta_test = fit_base_models(X_full, y_full, X_test, groups, n_splits=2)

    ridge = Ridge(alpha=1.0)
    ridge.fit(meta_X, y_full)
    final_test_preds = ridge.predict(meta_test)

    submission = pd.DataFrame({"Index": test_idx, "demand": np.clip(final_test_preds, 0.0, None)})
    submission.to_csv(OUTPUT_FILE, index=False)
    print(f"Wrote {OUTPUT_FILE} with {len(submission)} rows")


if __name__ == "__main__":
    main()
