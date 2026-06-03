# Best Model

- current best MAE: 0.0166625567379284
- timestamp achieved: 2026-06-03T18:48:17+00:00
- model name: TimeAwareStack
- feature set version: v2_timeaware_stack
- training script used: make_submission_timeaware.py
- git commit hash: nan
- experiment ID: ffdf1a46-f95f-48fb-8a8d-d3426c6446ab

## Full Hyperparameter Configuration

```json
{
  "catboost_params": {
    "allow_writing_files": false,
    "depth": 10,
    "iterations": 500,
    "l2_leaf_reg": 10,
    "learning_rate": 0.03,
    "loss_function": "MAE",
    "random_seed": 42,
    "random_strength": 2,
    "verbose": false
  },
  "group_split": "day",
  "lgbm_params": {
    "colsample_bytree": 0.7,
    "learning_rate": 0.01,
    "max_depth": 10,
    "min_child_samples": 10,
    "n_estimators": 300,
    "n_jobs": -1,
    "num_leaves": 127,
    "random_state": 42,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "subsample": 1.0
  },
  "meta_model": "Ridge(alpha=1.0)",
  "n_groups": 2,
  "xgb_params": {
    "colsample_bytree": 0.6,
    "eval_metric": "mae",
    "learning_rate": 0.02,
    "max_depth": 4,
    "min_child_weight": 5,
    "n_estimators": 300,
    "n_jobs": -1,
    "objective": "reg:squarederror",
    "random_state": 42,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "subsample": 0.6,
    "tree_method": "hist"
  }
}
```
