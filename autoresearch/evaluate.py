#!/usr/bin/env python3
"""
SGE AutoResearch: Multi-Target Evaluate

Reports on BOTH validation (2020-2022) and holdout test (2023-2026).
The SCORE= line uses the VAL set so the search tunes against val, not test.
Test metrics are printed for monitoring but never drive optimization.
"""
import sys
import json
import yaml
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import (
    f1_score, accuracy_score, classification_report,
    r2_score, mean_absolute_error,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "experiment.yaml"
DATA_PATH = ROOT / "data" / "m7_ranges_ES_all_features.parquet"
ARTIFACT_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"

REGIME_CLASSES = ["UPSIDE", "DOWNSIDE", "INSIDE", "OUTSIDE"]

# pe_prev_pred_cls → class name mapping (verified from data)
PRED_CLS_MAP = {0.0: "UPSIDE", 1.0: "DOWNSIDE", 2.0: "INSIDE", 3.0: "OUTSIDE"}


def derive_prediction_error_features(df):
    """Derive structured prediction error features from existing columns.

    Must match the derivation in train.py exactly so that meta["features"]
    columns exist in the DataFrame at evaluation time.
    """
    predicted = df['pe_prev_pred_cls'].map(PRED_CLS_MAP).fillna("UNKNOWN")
    actual = df['model'].astype(str).fillna("UNKNOWN")

    df['pe_error_type'] = predicted + "_" + actual
    df['pe_directional_miss'] = (
        ((predicted == "UPSIDE") & (actual == "DOWNSIDE")) |
        ((predicted == "DOWNSIDE") & (actual == "UPSIDE"))
    ).astype(float)
    df['pe_compression_miss'] = (
        (predicted.isin(["UPSIDE", "DOWNSIDE", "OUTSIDE"])) &
        (actual == "INSIDE")
    ).astype(float)
    df['pe_expansion_miss'] = (
        (predicted == "INSIDE") &
        (actual.isin(["UPSIDE", "DOWNSIDE", "OUTSIDE"]))
    ).astype(float)
    df['pe_volatility_miss'] = (
        (predicted.isin(["UPSIDE", "DOWNSIDE", "INSIDE"])) &
        (actual == "OUTSIDE")
    ).astype(float)

    severity = np.zeros(len(df))
    wrong = df['pe_prev_pred_wrong'].values
    severity[wrong == 1] = 1
    severity[df['pe_directional_miss'].values == 1] = 2
    df['pe_error_severity'] = severity

    df['pe_conf_when_wrong'] = df['pe_prev_pred_conf'] * df['pe_prev_pred_wrong']
    df['pe_surprise_vs_range'] = (
        df['pe_prev_range_signed_err_pct'] * df['pe_prev_pred_wrong']
    )
    return df


def prep_X(df_slice, features, cat_features):
    X = df_slice[features].copy()
    for c in cat_features:
        X[c] = X[c].fillna("NA").astype(str)
    num_features = [f for f in features if f not in cat_features]
    for c in num_features:
        X[c] = X[c].fillna(0)
    return X


def eval_multiclass(model, X, y_true):
    y_pred = model.predict(X).flatten()
    y_proba = model.predict_proba(X)

    macro_f1 = f1_score(y_true, y_pred, labels=REGIME_CLASSES, average="macro")
    top1_acc = accuracy_score(y_true, y_pred)

    top2_correct = 0
    model_classes = model.classes_.tolist()
    for i, true_label in enumerate(y_true):
        top2_idx = np.argsort(y_proba[i])[-2:]
        if true_label in [model_classes[j] for j in top2_idx]:
            top2_correct += 1
    top2_acc = top2_correct / len(y_true)

    actual_out = (np.array(y_true) == "OUTSIDE").mean()
    pred_out = (y_pred == "OUTSIDE").mean()

    return {
        "score": macro_f1,
        "macro_f1": macro_f1,
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "outside_cal_err": abs(actual_out - pred_out),
        "pred_outside_rate": pred_out,
        "actual_outside_rate": actual_out,
        "report": classification_report(y_true, y_pred, labels=REGIME_CLASSES, digits=4),
    }


def eval_binary(model, X, y_true):
    y_pred = model.predict(X).flatten().astype(float)
    return {
        "score": f1_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "pred_rate": y_pred.mean(),
        "actual_rate": y_true.mean(),
    }


def eval_regression(model, X, y_true):
    y_pred = model.predict(X).flatten()
    r2 = r2_score(y_true, y_pred)
    return {
        "score": max(0.0, r2),
        "r2": r2,
        "mae": mean_absolute_error(y_true, y_pred),
        "correlation": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else 0.0,
    }


def evaluate_split(cfg, meta, df, year_mask, split_name):
    """Evaluate all models on a given split."""
    features = meta["features"]
    cat_features = meta["cat_features"]

    results = {}
    composite_parts = []
    total_weight = 0.0

    for name, mcfg in cfg["models"].items():
        target_col = mcfg["target"]
        task = mcfg["task"]
        weight = mcfg.get("score_weight", 0.0)

        if task in ("multiclass", "binary"):
            model = CatBoostClassifier()
        else:
            model = CatBoostRegressor()
        model.load_model(str(ARTIFACT_DIR / f"{name}.cbm"))

        if task in ("multiclass", "binary"):
            valid = df[target_col].notna()
        else:
            valid = df[target_col].notna() & np.isfinite(df[target_col].astype(float))

        mask = valid & year_mask
        df_split = df.loc[mask]
        X = prep_X(df_split, features, cat_features)

        if task == "multiclass":
            y = df_split[target_col].values
            res = eval_multiclass(model, X, y)
        elif task == "binary":
            y = df_split[target_col].astype(float).values
            res = eval_binary(model, X, y)
        else:
            y = df_split[target_col].astype(float).values
            res = eval_regression(model, X, y)

        results[name] = res
        composite_parts.append(res["score"] * weight)
        total_weight += weight

    composite = sum(composite_parts) / total_weight if total_weight > 0 else 0.0
    return results, composite


def print_results(results, composite, split_name):
    """Print results for one split."""
    print(f"\n{'='*70}")
    print(f"  {split_name} RESULTS  |  COMPOSITE: {composite:.6f}")
    print(f"{'='*70}")
    for name, res in results.items():
        line = f"  [{name:12s}] "
        for k, v in res.items():
            if k == "report":
                continue
            if isinstance(v, float):
                line += f"{k}={v:.4f}  "
        print(line)


def main():
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    meta = joblib.load(ARTIFACT_DIR / "experiment_meta.joblib")
    df = pd.read_parquet(DATA_PATH)

    # Derive structured prediction error features (must match train.py)
    df = derive_prediction_error_features(df)

    # Build interactions
    for pair in cfg["feature_policy"].get("interactions", []):
        if isinstance(pair, list) and len(pair) == 2:
            a, b = pair
            if a in df.columns and b in df.columns:
                df[f"ix_{a}_x_{b}"] = df[a].astype(float) * df[b].astype(float)

    year = pd.to_datetime(df["day_date"]).dt.year
    sp = cfg["split"]

    val_mask = (year >= sp["val_start_year"]) & (year <= sp["val_end_year"])
    test_mask = year >= sp["test_start_year"]

    # Evaluate on BOTH splits
    val_results, val_composite = evaluate_split(cfg, meta, df, val_mask, "VALIDATION")
    test_results, test_composite = evaluate_split(cfg, meta, df, test_mask, "TEST")

    print_results(val_results, val_composite, "VALIDATION (2020-2022)")
    print_results(test_results, test_composite, "TEST (2023-2026)")

    # Regime report on test
    if "regime" in test_results and "report" in test_results["regime"]:
        print(f"\nRegime Classification (TEST):")
        print(test_results["regime"]["report"])

    # Per-session accuracy on test
    if "regime" in cfg["models"]:
        target_col = cfg["models"]["regime"]["target"]
        valid = df[target_col].notna() & test_mask
        df_test = df.loc[valid]
        regime_model = CatBoostClassifier()
        regime_model.load_model(str(ARTIFACT_DIR / "regime.cbm"))
        X_test = prep_X(df_test, meta["features"], meta["cat_features"])
        y_pred = regime_model.predict(X_test).flatten()
        y_test = df_test[target_col].values
        print("Per-Session Accuracy (TEST regime):")
        for sidx in sorted(df_test["session_idx"].unique()):
            m = df_test["session_idx"].values == sidx
            if m.sum() > 0:
                print(f"  Session {int(sidx)}: {accuracy_score(y_test[m], y_pred[m]):.4f}")

    # SCORE= uses VAL composite (tuning target)
    print(f"\nSCORE={val_composite:.6f}")
    print(f"TEST_SCORE={test_composite:.6f}")

    # Save record
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "val_composite": round(val_composite, 6),
        "test_composite": round(test_composite, 6),
        "val": {n: {k: round(v, 6) if isinstance(v, float) else v
                     for k, v in r.items() if k != "report"}
                for n, r in val_results.items()},
        "test": {n: {k: round(v, 6) if isinstance(v, float) else v
                      for k, v in r.items() if k != "report"}
                 for n, r in test_results.items()},
        "config": cfg,
        "n_features": len(meta["features"]),
    }
    log_path = EXPERIMENTS_DIR / "log.jsonl"
    with open(log_path, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"[eval] Record appended to {log_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
