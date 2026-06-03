from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_CSV = Path(__file__).resolve().parent / "results.csv"


def main() -> None:
    results = _load_results()
    if results.empty:
        print("No scored experiments logged yet.")
        return

    print(f"Best MAE: {results['mae'].min()}")
    print(f"Worst MAE: {results['mae'].max()}")
    print(f"Average MAE: {results['mae'].mean()}")
    if "r2" in results.columns:
        results["r2"] = pd.to_numeric(results["r2"], errors="coerce")
        print(f"Average R2: {results['r2'].mean()}")
    if "within_0_05_accuracy" in results.columns:
        results["within_0_05_accuracy"] = pd.to_numeric(results["within_0_05_accuracy"], errors="coerce")
        print(f"Average within 0.05 accuracy: {results['within_0_05_accuracy'].mean()}")
    if "within_0_1_accuracy" in results.columns:
        results["within_0_1_accuracy"] = pd.to_numeric(results["within_0_1_accuracy"], errors="coerce")
        print(f"Average within 0.1 accuracy: {results['within_0_1_accuracy'].mean()}")

    print("\nParameter correlations with MAE")
    correlations = _parameter_correlations(results)
    if correlations.empty:
        print("Not enough numeric hyperparameter variation to compute correlations.")
    else:
        print(correlations.to_string(index=False))

    print("\nPerformance grouped by feature set")
    grouped = (
        results.groupby("feature_set_version")["mae"]
        .agg(["count", "min", "mean", "max"])
        .sort_values("min", ascending=True)
        .reset_index()
    )
    print(grouped.to_string(index=False))

    if "r2" in results.columns:
        print("\nPerformance grouped by feature set (R2)")
        r2_results = results.dropna(subset=["r2"])
        grouped_r2 = (
            r2_results.groupby("feature_set_version")["r2"]
            .agg(["count", "min", "mean", "max"])
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        print(grouped_r2.to_string(index=False))

    if "within_0_05_accuracy" in results.columns:
        print("\nPerformance grouped by feature set (within 0.05 accuracy)")
        acc_results = results.dropna(subset=["within_0_05_accuracy"])
        grouped_acc = (
            acc_results.groupby("feature_set_version")["within_0_05_accuracy"]
            .agg(["count", "min", "mean", "max"])
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        print(grouped_acc.to_string(index=False))

    if "within_0_1_accuracy" in results.columns:
        print("\nPerformance grouped by feature set (within 0.1 accuracy)")
        acc01_results = results.dropna(subset=["within_0_1_accuracy"])
        grouped_acc01 = (
            acc01_results.groupby("feature_set_version")["within_0_1_accuracy"]
            .agg(["count", "min", "mean", "max"])
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        print(grouped_acc01.to_string(index=False))


def _load_results() -> pd.DataFrame:
    if not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0:
        return pd.DataFrame()
    results = pd.read_csv(RESULTS_CSV)
    if "mae" not in results.columns:
        return pd.DataFrame()
    results["mae"] = pd.to_numeric(results["mae"], errors="coerce")
    return results.dropna(subset=["mae"])


def _parameter_correlations(results: pd.DataFrame) -> pd.DataFrame:
    params = []
    for _, row in results.iterrows():
        try:
            params.append(json.loads(row.get("hyperparameters_json", "{}")))
        except json.JSONDecodeError:
            params.append({})

    param_frame = pd.DataFrame(params)
    if param_frame.empty:
        return pd.DataFrame()

    numeric_params = param_frame.apply(pd.to_numeric, errors="coerce")
    numeric_params["mae"] = results["mae"].to_numpy()
    correlations = []
    for column in numeric_params.columns:
        if column == "mae":
            continue
        series = numeric_params[column]
        valid = pd.DataFrame({"param": series, "mae": numeric_params["mae"]}).dropna()
        if len(valid) < 3 or valid["param"].nunique() < 2:
            continue
        corr = valid["param"].corr(valid["mae"])
        if np.isfinite(corr):
            correlations.append({"parameter": column, "correlation_with_mae": corr})
    correlation_frame = pd.DataFrame(correlations)
    if correlation_frame.empty:
        return correlation_frame
    return correlation_frame.sort_values("correlation_with_mae", key=lambda s: s.abs(), ascending=False)


if __name__ == "__main__":
    main()
