#!/usr/bin/env python3
"""
Experiment: Break-prediction stacking for high/low level models.

Hypothesis: If we first predict break_high and break_low, then feed those
probabilities as extra features into the high_level and low_level regression
models, we can improve R² for predicting where the high and low will be.

Approach:
  1. Train break_high / break_low models on train set
  2. Get P(break) predictions using 5-fold CV on train (no leakage)
     and clean predictions on val/test
  3. Train high_level / low_level models WITH and WITHOUT break probs
  4. Compare R², MAE, and correlation
"""
import time
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "experiment.yaml"
DATA_PATH = ROOT / "data" / "m7_ranges_ES_all_features.parquet"

METADATA_COLS = {"symbol", "day_date", "session", "session_idx", "start", "end", "end_ts", "week_id",
                 "DR_high_ts", "DR_low_ts"}
LABEL_COLS = {"model", "model_vs_wddrb"}
EXCLUDED_PREFIXES = ("next_", "target_")


def get_safe_features(df, cfg):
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
    num_features = [f for f in features if f not in cat_features]
    X[num_features] = X[num_features].fillna(0)
    return X


def train_binary(X_train, y_train, X_val, y_val, cat_features, cfg_override):
    model = CatBoostClassifier(
        depth=cfg_override["depth"],
        learning_rate=cfg_override["learning_rate"],
        l2_leaf_reg=cfg_override["l2_leaf_reg"],
        iterations=cfg_override["iterations"],
        random_seed=42, verbose=0,
        cat_features=cat_features if cat_features else None,
        loss_function="Logloss",
        eval_metric="F1",
        auto_class_weights="Balanced",
        posterior_sampling=cfg_override.get("posterior_sampling", False),
        boosting_type=cfg_override.get("boosting_type", "Plain"),
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=400)
    return model


def train_regression(X_train, y_train, X_val, y_val, cat_features, cfg_override):
    model = CatBoostRegressor(
        depth=cfg_override["depth"],
        learning_rate=cfg_override["learning_rate"],
        l2_leaf_reg=cfg_override["l2_leaf_reg"],
        iterations=cfg_override["iterations"],
        grow_policy=cfg_override.get("grow_policy", "SymmetricTree"),
        num_leaves=cfg_override.get("num_leaves", 31),
        min_data_in_leaf=cfg_override.get("min_data_in_leaf", 1),
        random_seed=42, verbose=0,
        cat_features=cat_features if cat_features else None,
        loss_function="RMSE",
        eval_metric="R2",
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=400)
    return model


def get_oof_break_predictions(X_train, y_train_bh, y_train_bl, cat_features,
                              bh_cfg, bl_cfg, n_folds=5):
    """Get out-of-fold break predictions on training data to avoid leakage."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    oof_bh_prob = np.zeros(len(X_train))
    oof_bl_prob = np.zeros(len(X_train))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr = X_train.iloc[tr_idx]
        X_vl = X_train.iloc[val_idx]

        # break_high
        y_tr_bh = y_train_bh.iloc[tr_idx]
        y_vl_bh = y_train_bh.iloc[val_idx]
        m_bh = train_binary(X_tr, y_tr_bh, X_vl, y_vl_bh, cat_features, bh_cfg)
        oof_bh_prob[val_idx] = m_bh.predict_proba(X_vl)[:, 1]

        # break_low
        y_tr_bl = y_train_bl.iloc[tr_idx]
        y_vl_bl = y_train_bl.iloc[val_idx]
        m_bl = train_binary(X_tr, y_tr_bl, X_vl, y_vl_bl, cat_features, bl_cfg)
        oof_bl_prob[val_idx] = m_bl.predict_proba(X_vl)[:, 1]

        print(f"    Fold {fold+1}/{n_folds} done")

    return oof_bh_prob, oof_bl_prob


def evaluate_regression(model, X, y_true, label):
    y_pred = model.predict(X).flatten()
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    print(f"    {label}: R²={r2:.4f}  MAE={mae:.4f}  corr={corr:.4f}")
    return {"r2": r2, "mae": mae, "corr": corr}


def main():
    t0 = time.time()
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    df = pd.read_parquet(DATA_PATH)
    features = get_safe_features(df, cfg)
    cat_features = [f for f in features if df[f].dtype == "object"]

    year = pd.to_datetime(df["day_date"]).dt.year
    train_mask = year <= 2019
    val_mask = (year >= 2020) & (year <= 2022)
    test_mask = year >= 2023

    # Best configs from research
    bh_cfg = {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 10.0,
              "iterations": 2000, "posterior_sampling": True, "boosting_type": "Plain"}
    bl_cfg = {"depth": 5, "learning_rate": 0.02, "l2_leaf_reg": 20.0,
              "iterations": 2000, "posterior_sampling": True, "boosting_type": "Ordered"}
    hl_cfg = {"depth": 8, "learning_rate": 0.01, "l2_leaf_reg": 25.0,
              "iterations": 8000, "grow_policy": "Lossguide", "num_leaves": 64,
              "min_data_in_leaf": 30}
    ll_cfg = {"depth": 8, "learning_rate": 0.01, "l2_leaf_reg": 25.0,
              "iterations": 8000, "grow_policy": "Lossguide", "num_leaves": 64,
              "min_data_in_leaf": 30}

    # Valid rows for regression targets
    hl_valid = df["next_high_std"].notna() & np.isfinite(df["next_high_std"].astype(float))
    ll_valid = df["next_low_std"].notna() & np.isfinite(df["next_low_std"].astype(float))
    bh_valid = df["target_next_breaks_cur_high"].notna()
    bl_valid = df["target_next_breaks_cur_low"].notna()
    # Use rows valid for ALL targets
    all_valid = hl_valid & ll_valid & bh_valid & bl_valid

    print("=" * 70)
    print("EXPERIMENT: Break-Prediction Stacking for High/Low Level")
    print("=" * 70)
    print(f"Features: {len(features)}")
    print(f"Train: {(all_valid & train_mask).sum()} rows")
    print(f"Val:   {(all_valid & val_mask).sum()} rows")
    print(f"Test:  {(all_valid & test_mask).sum()} rows")

    # Prepare data
    tr = all_valid & train_mask
    vl = all_valid & val_mask
    te = all_valid & test_mask

    X_train = prep_X(df.loc[tr], features, cat_features)
    X_val = prep_X(df.loc[vl], features, cat_features)
    X_test = prep_X(df.loc[te], features, cat_features)

    y_train_bh = df.loc[tr, "target_next_breaks_cur_high"].astype(float)
    y_train_bl = df.loc[tr, "target_next_breaks_cur_low"].astype(float)
    y_val_bh = df.loc[vl, "target_next_breaks_cur_high"].astype(float)
    y_val_bl = df.loc[vl, "target_next_breaks_cur_low"].astype(float)

    y_train_hl = df.loc[tr, "next_high_std"].astype(float)
    y_val_hl = df.loc[vl, "next_high_std"].astype(float)
    y_test_hl = df.loc[te, "next_high_std"].astype(float)

    y_train_ll = df.loc[tr, "next_low_std"].astype(float)
    y_val_ll = df.loc[vl, "next_low_std"].astype(float)
    y_test_ll = df.loc[te, "next_low_std"].astype(float)

    # ===================================================================
    # STEP 1: Train break models on full training set (for val/test preds)
    # ===================================================================
    print("\n[Step 1] Training break_high and break_low on train set...")
    bh_model = train_binary(X_train, y_train_bh, X_val, y_val_bh, cat_features, bh_cfg)
    print(f"  break_high best_iter={bh_model.get_best_iteration()}")
    bl_model = train_binary(X_train, y_train_bl, X_val, y_val_bl, cat_features, bl_cfg)
    print(f"  break_low best_iter={bl_model.get_best_iteration()}")

    # Break predictions on val/test (clean — no leakage)
    val_bh_prob = bh_model.predict_proba(X_val)[:, 1]
    val_bl_prob = bl_model.predict_proba(X_val)[:, 1]
    test_bh_prob = bh_model.predict_proba(X_test)[:, 1]
    test_bl_prob = bl_model.predict_proba(X_test)[:, 1]

    # ===================================================================
    # STEP 2: Get out-of-fold break predictions on train (avoids leakage)
    # ===================================================================
    print("\n[Step 2] Getting out-of-fold break predictions on train set (5-fold CV)...")
    oof_bh_prob, oof_bl_prob = get_oof_break_predictions(
        X_train, y_train_bh, y_train_bl, cat_features, bh_cfg, bl_cfg, n_folds=5)
    print(f"  OOF break_high: mean={oof_bh_prob.mean():.3f}, std={oof_bh_prob.std():.3f}")
    print(f"  OOF break_low:  mean={oof_bl_prob.mean():.3f}, std={oof_bl_prob.std():.3f}")

    # ===================================================================
    # STEP 3: BASELINE — Train high/low WITHOUT break features
    # ===================================================================
    print("\n" + "=" * 70)
    print("BASELINE: high_level and low_level WITHOUT break predictions")
    print("=" * 70)

    print("\n  Training high_level (baseline)...")
    hl_baseline = train_regression(X_train, y_train_hl, X_val, y_val_hl, cat_features, hl_cfg)
    print(f"  best_iter={hl_baseline.get_best_iteration()}")
    print("  high_level baseline results:")
    hl_base_val = evaluate_regression(hl_baseline, X_val, y_val_hl.values, "VAL")
    hl_base_test = evaluate_regression(hl_baseline, X_test, y_test_hl.values, "TEST")

    print("\n  Training low_level (baseline)...")
    ll_baseline = train_regression(X_train, y_train_ll, X_val, y_val_ll, cat_features, ll_cfg)
    print(f"  best_iter={ll_baseline.get_best_iteration()}")
    print("  low_level baseline results:")
    ll_base_val = evaluate_regression(ll_baseline, X_val, y_val_ll.values, "VAL")
    ll_base_test = evaluate_regression(ll_baseline, X_test, y_test_ll.values, "TEST")

    # ===================================================================
    # STEP 4: STACKED — Train high/low WITH break probabilities as features
    # ===================================================================
    print("\n" + "=" * 70)
    print("STACKED: high_level and low_level WITH break predictions")
    print("=" * 70)

    # Add break probs as extra features
    stacked_features = features + ["break_high_prob", "break_low_prob"]

    X_train_stacked = X_train.copy()
    X_train_stacked["break_high_prob"] = oof_bh_prob
    X_train_stacked["break_low_prob"] = oof_bl_prob

    X_val_stacked = X_val.copy()
    X_val_stacked["break_high_prob"] = val_bh_prob
    X_val_stacked["break_low_prob"] = val_bl_prob

    X_test_stacked = X_test.copy()
    X_test_stacked["break_high_prob"] = test_bh_prob
    X_test_stacked["break_low_prob"] = test_bl_prob

    # Cat features stay the same (new features are numeric)
    print("\n  Training high_level (stacked)...")
    hl_stacked = train_regression(X_train_stacked, y_train_hl, X_val_stacked, y_val_hl,
                                  cat_features, hl_cfg)
    print(f"  best_iter={hl_stacked.get_best_iteration()}")
    print("  high_level stacked results:")
    hl_stack_val = evaluate_regression(hl_stacked, X_val_stacked, y_val_hl.values, "VAL")
    hl_stack_test = evaluate_regression(hl_stacked, X_test_stacked, y_test_hl.values, "TEST")

    print("\n  Training low_level (stacked)...")
    ll_stacked = train_regression(X_train_stacked, y_train_ll, X_val_stacked, y_val_ll,
                                  cat_features, ll_cfg)
    print(f"  best_iter={ll_stacked.get_best_iteration()}")
    print("  low_level stacked results:")
    ll_stack_val = evaluate_regression(ll_stacked, X_val_stacked, y_val_ll.values, "VAL")
    ll_stack_test = evaluate_regression(ll_stacked, X_test_stacked, y_test_ll.values, "TEST")

    # ===================================================================
    # STEP 5: Also check break predictions as ONLY features (pure signal)
    # ===================================================================
    print("\n" + "=" * 70)
    print("BREAK-ONLY: high/low using ONLY break_high_prob + break_low_prob")
    print("=" * 70)

    break_only_features = ["break_high_prob", "break_low_prob"]
    X_train_bo = X_train_stacked[break_only_features]
    X_val_bo = X_val_stacked[break_only_features]
    X_test_bo = X_test_stacked[break_only_features]

    bo_cfg = {"depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 10,
              "iterations": 1000, "grow_policy": "SymmetricTree", "num_leaves": 31,
              "min_data_in_leaf": 30}

    print("\n  Training high_level (break-only)...")
    hl_bo = train_regression(X_train_bo, y_train_hl, X_val_bo, y_val_hl, [], bo_cfg)
    print("  high_level break-only results:")
    hl_bo_val = evaluate_regression(hl_bo, X_val_bo, y_val_hl.values, "VAL")
    hl_bo_test = evaluate_regression(hl_bo, X_test_bo, y_test_hl.values, "TEST")

    print("\n  Training low_level (break-only)...")
    ll_bo = train_regression(X_train_bo, y_train_ll, X_val_bo, y_val_ll, [], bo_cfg)
    print("  low_level break-only results:")
    ll_bo_val = evaluate_regression(ll_bo, X_val_bo, y_val_ll.values, "VAL")
    ll_bo_test = evaluate_regression(ll_bo, X_test_bo, y_test_ll.values, "TEST")

    # ===================================================================
    # STEP 6: Feature importance of break features in stacked model
    # ===================================================================
    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE: Break features in stacked models")
    print("=" * 70)

    hl_imp = hl_stacked.get_feature_importance()
    hl_feat_names = stacked_features
    hl_ranked = sorted(zip(hl_feat_names, hl_imp), key=lambda x: -x[1])
    print("\n  high_level — top 10 features:")
    for i, (fname, imp) in enumerate(hl_ranked[:10]):
        marker = " <<<" if "break" in fname else ""
        print(f"    {i+1}. {fname}: {imp:.2f}{marker}")
    # Find break feature ranks
    for fname, imp in hl_ranked:
        if "break" in fname:
            rank = hl_ranked.index((fname, imp)) + 1
            print(f"  >> {fname}: rank={rank}/{len(hl_ranked)}, importance={imp:.2f}")

    ll_imp = ll_stacked.get_feature_importance()
    ll_ranked = sorted(zip(hl_feat_names, ll_imp), key=lambda x: -x[1])
    print("\n  low_level — top 10 features:")
    for i, (fname, imp) in enumerate(ll_ranked[:10]):
        marker = " <<<" if "break" in fname else ""
        print(f"    {i+1}. {fname}: {imp:.2f}{marker}")
    for fname, imp in ll_ranked:
        if "break" in fname:
            rank = ll_ranked.index((fname, imp)) + 1
            print(f"  >> {fname}: rank={rank}/{len(ll_ranked)}, importance={imp:.2f}")

    # ===================================================================
    # SUMMARY
    # ===================================================================
    print("\n" + "=" * 70)
    print("SUMMARY COMPARISON")
    print("=" * 70)
    print(f"\n{'Model':<20} {'Approach':<15} {'Val R²':>10} {'Test R²':>10} {'Val MAE':>10} {'Test MAE':>10}")
    print("-" * 75)
    print(f"{'high_level':<20} {'Baseline':<15} {hl_base_val['r2']:>10.4f} {hl_base_test['r2']:>10.4f} {hl_base_val['mae']:>10.4f} {hl_base_test['mae']:>10.4f}")
    print(f"{'high_level':<20} {'+ Break probs':<15} {hl_stack_val['r2']:>10.4f} {hl_stack_test['r2']:>10.4f} {hl_stack_val['mae']:>10.4f} {hl_stack_test['mae']:>10.4f}")
    print(f"{'high_level':<20} {'Break ONLY':<15} {hl_bo_val['r2']:>10.4f} {hl_bo_test['r2']:>10.4f} {hl_bo_val['mae']:>10.4f} {hl_bo_test['mae']:>10.4f}")
    print()
    print(f"{'low_level':<20} {'Baseline':<15} {ll_base_val['r2']:>10.4f} {ll_base_test['r2']:>10.4f} {ll_base_val['mae']:>10.4f} {ll_base_test['mae']:>10.4f}")
    print(f"{'low_level':<20} {'+ Break probs':<15} {ll_stack_val['r2']:>10.4f} {ll_stack_test['r2']:>10.4f} {ll_stack_val['mae']:>10.4f} {ll_stack_test['mae']:>10.4f}")
    print(f"{'low_level':<20} {'Break ONLY':<15} {ll_bo_val['r2']:>10.4f} {ll_bo_test['r2']:>10.4f} {ll_bo_val['mae']:>10.4f} {ll_bo_test['mae']:>10.4f}")

    print(f"\n  high_level delta (stacked - baseline):")
    print(f"    Val R²:  {hl_stack_val['r2'] - hl_base_val['r2']:+.4f}")
    print(f"    Test R²: {hl_stack_test['r2'] - hl_base_test['r2']:+.4f}")
    print(f"  low_level delta (stacked - baseline):")
    print(f"    Val R²:  {ll_stack_val['r2'] - ll_base_val['r2']:+.4f}")
    print(f"    Test R²: {ll_stack_test['r2'] - ll_base_test['r2']:+.4f}")

    elapsed = time.time() - t0
    print(f"\nTotal elapsed: {elapsed:.0f}s")


if __name__ == "__main__":
    main()
