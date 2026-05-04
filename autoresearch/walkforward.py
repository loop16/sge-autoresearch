#!/usr/bin/env python3
"""
SGE AutoResearch: Walk-Forward Validation

Trains on an expanding window and tests on the next year, rolling 2016-2026.
Use this ONLY after finding a confident config via search.py.

Windows:
  train 2008-2015, test 2016
  train 2008-2016, test 2017
  ...
  train 2008-2024, test 2025

Usage:
    python3 autoresearch/walkforward.py
    python3 autoresearch/walkforward.py --start-test 2018
"""
import argparse
import sys
import time
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, accuracy_score, r2_score, mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "experiment.yaml"
DATA_PATH = ROOT / "data" / "m7_ranges_ES_all_features.parquet"
EXPERIMENTS_DIR = ROOT / "experiments"

METADATA_COLS = {"symbol", "day_date", "session", "session_idx", "start", "end", "end_ts", "week_id",
                 "DR_high_ts", "DR_low_ts"}
LABEL_COLS = {"model", "model_vs_wddrb"}
EXCLUDED_PREFIXES = ("next_", "target_")
REGIME_CLASSES = ["UPSIDE", "DOWNSIDE", "INSIDE", "OUTSIDE"]


def get_safe_features(df, cfg):
    # Override: always use full manifold (512 features) for maximum signal
    features = [c for c in df.columns
                if c not in METADATA_COLS
                and c not in LABEL_COLS
                and not any(c.startswith(p) for p in EXCLUDED_PREFIXES)]

    drop = set(cfg["feature_policy"].get("drop", []))
    if drop:
        features = [f for f in features if f not in drop]

    features = [f for f in features
                if f not in METADATA_COLS
                and f not in LABEL_COLS
                and not any(f.startswith(p) for p in EXCLUDED_PREFIXES)
                and f in df.columns]
    return features


def prep_X(df_slice, features, cat_features):
    X = df_slice[features].copy()
    for c in cat_features:
        X[c] = X[c].fillna("NA").astype(str)
    num = [f for f in features if f not in cat_features]
    X[num] = X[num].fillna(0)
    return X


def train_and_eval_one(name, mcfg, X_train, y_train, X_test, y_test, cat_features):
    task = mcfg["task"]
    common = dict(
        depth=mcfg["depth"],
        learning_rate=mcfg["learning_rate"],
        l2_leaf_reg=mcfg["l2_leaf_reg"],
        iterations=mcfg["iterations"],
        random_seed=42, verbose=0,
        cat_features=cat_features if cat_features else None,
    )
    # Pass through Lossguide params if present
    for extra_key in ("grow_policy", "num_leaves", "min_data_in_leaf", "rsm"):
        if extra_key in mcfg:
            common[extra_key] = mcfg[extra_key]

    if task == "multiclass":
        model = CatBoostClassifier(
            **common,
            auto_class_weights="Balanced",
            loss_function="MultiClass",
            eval_metric="TotalF1:average=Macro",
        )
    elif task == "binary":
        model = CatBoostClassifier(
            **common, loss_function="Logloss",
            eval_metric="F1", auto_class_weights="Balanced",
        )
    else:
        model = CatBoostRegressor(
            **common, loss_function="RMSE", eval_metric="R2",
        )

    model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=400)

    if task == "multiclass":
        y_pred = model.predict(X_test).flatten()
        return {
            "macro_f1": f1_score(y_test, y_pred, labels=REGIME_CLASSES, average="macro"),
            "top1_acc": accuracy_score(y_test, y_pred),
        }
    elif task == "binary":
        y_pred = model.predict(X_test).flatten().astype(float)
        return {
            "f1": f1_score(y_test, y_pred),
            "accuracy": accuracy_score(y_test, y_pred),
        }
    else:
        y_pred = model.predict(X_test).flatten()
        r2 = r2_score(y_test, y_pred)
        return {
            "r2": r2,
            "mae": mean_absolute_error(y_test, y_pred),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-test", type=int, default=2016)
    parser.add_argument("--end-test", type=int, default=2025)
    args = parser.parse_args()

    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    # Apply same optimized overrides as train.py
    # Regime: Lossguide with 128 leaves
    cfg["models"]["regime"]["depth"] = 10
    cfg["models"]["regime"]["learning_rate"] = 0.05
    cfg["models"]["regime"]["l2_leaf_reg"] = 30.0
    cfg["models"]["regime"]["iterations"] = 3000
    cfg["models"]["regime"]["grow_policy"] = "Lossguide"
    cfg["models"]["regime"]["num_leaves"] = 128
    cfg["models"]["regime"]["min_data_in_leaf"] = 30

    # Regression: Lossguide with 64 leaves
    for rname in ("range_size", "high_level", "low_level"):
        cfg["models"][rname]["iterations"] = 5000
        cfg["models"][rname]["depth"] = 8
        cfg["models"][rname]["l2_leaf_reg"] = 25.0
        cfg["models"][rname]["grow_policy"] = "Lossguide"
        cfg["models"][rname]["num_leaves"] = 64
        cfg["models"][rname]["min_data_in_leaf"] = 30

    # Binary: SymmetricTree (regularized for 512 features)
    for bname in ("break_high", "break_low"):
        cfg["models"][bname]["depth"] = 5
        cfg["models"][bname]["learning_rate"] = 0.02
        cfg["models"][bname]["l2_leaf_reg"] = 20.0
        cfg["models"][bname]["iterations"] = 2000

    df = pd.read_parquet(DATA_PATH)
    features = get_safe_features(df, cfg)

    # Build interactions
    for pair in cfg["feature_policy"].get("interactions", []):
        if isinstance(pair, list) and len(pair) == 2:
            a, b = pair
            if a in df.columns and b in df.columns:
                df[f"ix_{a}_x_{b}"] = df[a].astype(float) * df[b].astype(float)
                features.append(f"ix_{a}_x_{b}")

    cat_features = [f for f in features if df[f].dtype == "object"]
    year = pd.to_datetime(df["day_date"]).dt.year
    max_year = int(year.max())

    print("=" * 80)
    print("SGE WALK-FORWARD VALIDATION")
    print(f"Rolling test years: {args.start_test} → {min(args.end_test, max_year)}")
    print("=" * 80)

    all_wf_results = {}

    for test_year in range(args.start_test, min(args.end_test, max_year) + 1):
        train_end = test_year - 1
        print(f"\n--- Window: train ≤{train_end}, test={test_year} ---")

        year_results = {}
        for name, mcfg in cfg["models"].items():
            target_col = mcfg["target"]
            task = mcfg["task"]

            if task in ("multiclass", "binary"):
                valid = df[target_col].notna()
            else:
                valid = df[target_col].notna() & np.isfinite(df[target_col].astype(float))

            t_mask = valid & (year <= train_end)
            te_mask = valid & (year == test_year)

            if t_mask.sum() == 0 or te_mask.sum() == 0:
                continue

            X_train = prep_X(df.loc[t_mask], features, cat_features)
            X_test = prep_X(df.loc[te_mask], features, cat_features)

            if task == "multiclass":
                y_train, y_test = df.loc[t_mask, target_col], df.loc[te_mask, target_col]
            else:
                y_train = df.loc[t_mask, target_col].astype(float)
                y_test = df.loc[te_mask, target_col].astype(float)

            res = train_and_eval_one(name, mcfg, X_train, y_train.values, X_test, y_test.values, cat_features)
            year_results[name] = res

            metrics_str = "  ".join(f"{k}={v:.4f}" for k, v in res.items())
            print(f"  [{name:12s}] {metrics_str}")

        all_wf_results[test_year] = year_results

    # Summary table
    print("\n" + "=" * 80)
    print("WALK-FORWARD SUMMARY")
    print("=" * 80)

    model_names = list(cfg["models"].keys())
    for name in model_names:
        task = cfg["models"][name]["task"]
        key = "macro_f1" if task == "multiclass" else ("f1" if task == "binary" else "r2")
        values = []
        for yr in sorted(all_wf_results.keys()):
            if name in all_wf_results[yr] and key in all_wf_results[yr][name]:
                values.append(all_wf_results[yr][name][key])

        if values:
            avg = np.mean(values)
            std = np.std(values)
            mn = np.min(values)
            mx = np.max(values)
            print(f"  [{name:12s}] {key:10s}  avg={avg:.4f}  std={std:.4f}  "
                  f"min={mn:.4f}  max={mx:.4f}  ({len(values)} years)")

    # Save
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    import json
    wf_path = EXPERIMENTS_DIR / "walkforward_results.json"
    # Convert numpy to python types
    serializable = {}
    for yr, yr_res in all_wf_results.items():
        serializable[str(yr)] = {
            n: {k: round(float(v), 6) for k, v in r.items()}
            for n, r in yr_res.items()
        }
    with open(wf_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n[wf] Results saved to {wf_path}")


if __name__ == "__main__":
    main()
