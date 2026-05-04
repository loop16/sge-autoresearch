#!/usr/bin/env python3
"""
SGE AutoResearch: Multi-Target Train — 7.5-Minute Budget Edition

Architecture (speed-optimized):
- Regime: Single model (temporal weighting) — ~8s
- Binary break_high: d3+d6 with val-optimized F1 weights — ~45s
- Binary break_low: d10 only (gets 100% weight) — ~240s
- Range_size: d3+Huber d6 (d6/d10 RMSE get 0% weight) — ~54s
- High/Low: Decomposition via mid+hr, OLS joint optimization
  - mid: d6+Huber (d3/d10 dropped — d3 gets 0%, d10 slow) — ~78s
  - hr: d6+Huber (d3/d10 dropped — both get 0%) — ~94s
Total estimate: ~530s = 8.8 min (headroom for GPU variance)

All optimization tricks preserved: val-optimized weights, OLS joint,
Huber loss diversity, temporal weighting.
"""
import sys
import time
import yaml
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier, CatBoostRegressor, sum_models

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "experiment.yaml"
DATA_PATH = ROOT / "data" / "m7_ranges_ES_all_features.parquet"
ARTIFACT_DIR = ROOT / "artifacts"

METADATA_COLS = {"symbol", "day_date", "session", "session_idx", "start", "end", "end_ts", "week_id",
                 "DR_high_ts", "DR_low_ts"}
LABEL_COLS = {"model", "model_vs_wddrb"}
EXCLUDED_PREFIXES = ("next_", "target_")

PRED_CLS_MAP = {0.0: "UPSIDE", 1.0: "DOWNSIDE", 2.0: "INSIDE", 3.0: "OUTSIDE"}


def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def derive_prediction_error_features(df):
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

    new_features = [
        'pe_error_type', 'pe_directional_miss', 'pe_compression_miss',
        'pe_expansion_miss', 'pe_volatility_miss', 'pe_error_severity',
        'pe_conf_when_wrong', 'pe_surprise_vs_range',
    ]
    return df, new_features


def get_safe_features(df, cfg):
    features = [c for c in df.columns
                if c not in METADATA_COLS
                and c not in LABEL_COLS
                and not any(c.startswith(p) for p in EXCLUDED_PREFIXES)
                and c in df.columns]
    drop = set(cfg["feature_policy"].get("drop", []))
    if drop:
        features = [f for f in features if f not in drop]
    return features


def build_interactions(df, cfg, features):
    interactions = cfg["feature_policy"].get("interactions", [])
    new_cols = []
    for pair in interactions:
        if isinstance(pair, list) and len(pair) == 2:
            a, b = pair
            if a in df.columns and b in df.columns:
                col_name = f"ix_{a}_x_{b}"
                df[col_name] = df[a].astype(float) * df[b].astype(float)
                new_cols.append(col_name)
    return df, features + new_cols


def prep_X(df_slice, features, cat_features):
    X = df_slice[features].copy()
    for c in cat_features:
        X[c] = X[c].fillna("NA").astype(str)
    num_features = [f for f in features if f not in cat_features]
    for c in num_features:
        X[c] = X[c].fillna(0)
    return X


def compute_temporal_weights(df, mask):
    """Give more weight to recent training data (closer to val period)."""
    years = pd.to_datetime(df.loc[mask, 'day_date']).dt.year.values.astype(float)
    min_y, max_y = years.min(), years.max()
    if max_y == min_y:
        return np.ones(len(years))
    weights = 0.5 + 1.0 * (years - min_y) / (max_y - min_y)
    return weights


def optimize_binary_ensemble_weights(models, X_val, y_val, label=""):
    """Find optimal weights for binary ensemble via grid search on val F1."""
    from sklearn.metrics import f1_score as f1_fn
    raws = [m.predict(X_val, prediction_type='RawFormulaVal').flatten() for m in models]
    n = len(models)
    y = y_val.values if hasattr(y_val, 'values') else np.array(y_val)

    best_w = None
    best_f1 = -1.0

    step = 0.02
    if n == 2:
        for a in np.arange(0.0, 1.0 + step/2, step):
            b = 1.0 - a
            raw_sum = a * raws[0] + b * raws[1]
            y_pred = (raw_sum > 0).astype(float)
            f1 = f1_fn(y, y_pred)
            if f1 > best_f1:
                best_f1 = f1
                best_w = [round(a, 2), round(b, 2)]
    elif n == 3:
        for a in np.arange(0.0, 1.0 + step/2, step):
            for b in np.arange(0.0, 1.0 - a + step/2, step):
                c = round(1.0 - a - b, 2)
                if c < -0.001:
                    continue
                c = max(0.0, c)
                raw_sum = a * raws[0] + b * raws[1] + c * raws[2]
                y_pred = (raw_sum > 0).astype(float)
                f1 = f1_fn(y, y_pred)
                if f1 > best_f1:
                    best_f1 = f1
                    best_w = [round(a, 2), round(b, 2), c]
    else:
        best_w = [1.0 / n] * n

    print(f"  [{label}] optimized binary weights: {[f'{w:.2f}' for w in best_w]} (val F1={best_f1:.4f})")
    return best_w


def optimize_multiclass_ensemble_weights(models, X_val, y_val, label=""):
    """Find optimal weights for multiclass ensemble via grid search on val macro F1."""
    from sklearn.metrics import f1_score as f1_fn
    raws = [m.predict(X_val, prediction_type='RawFormulaVal') for m in models]
    n = len(models)
    y = y_val.values if hasattr(y_val, 'values') else np.array(y_val)
    # Use model's own class ordering for argmax mapping
    classes_arr = np.array(models[0].classes_.tolist())
    all_labels = classes_arr.tolist()

    best_w = None
    best_f1 = -1.0
    step = 0.05

    if n == 2:
        for a in np.arange(0.0, 1.0 + step/2, step):
            b = round(1.0 - a, 2)
            raw_sum = a * raws[0] + b * raws[1]
            y_pred = classes_arr[np.argmax(raw_sum, axis=1)]
            f1 = f1_fn(y, y_pred, labels=all_labels, average='macro')
            if f1 > best_f1:
                best_f1 = f1
                best_w = [round(a, 2), b]
    elif n == 3:
        for a in np.arange(0.0, 1.0 + step/2, step):
            for b in np.arange(0.0, 1.0 - a + step/2, step):
                c = round(1.0 - a - b, 2)
                if c < -0.001:
                    continue
                c = max(0.0, c)
                raw_sum = a * raws[0] + b * raws[1] + c * raws[2]
                y_pred = classes_arr[np.argmax(raw_sum, axis=1)]
                f1 = f1_fn(y, y_pred, labels=all_labels, average='macro')
                if f1 > best_f1:
                    best_f1 = f1
                    best_w = [round(a, 2), round(b, 2), c]
    else:
        best_w = [1.0 / n] * n

    print(f"  [{label}] optimized multiclass weights: {[f'{w:.2f}' for w in best_w]} (val macro_f1={best_f1:.4f})")
    return best_w


def optimize_ensemble_weights(models, X_val, y_val, label=""):
    """Find optimal weights for regression ensemble via grid search on val set."""
    preds = [m.predict(X_val).flatten() for m in models]
    n = len(models)
    y = y_val.values if hasattr(y_val, 'values') else y_val

    best_w = None
    best_mse = float('inf')

    step = 0.01
    if n == 2:
        for a in np.arange(0.0, 1.0 + step/2, step):
            b = 1.0 - a
            pred = a * preds[0] + b * preds[1]
            mse = ((pred - y) ** 2).mean()
            if mse < best_mse:
                best_mse = mse
                best_w = [round(a, 2), round(b, 2)]
    elif n == 3:
        for a in np.arange(0.0, 1.0 + step/2, step):
            for b in np.arange(0.0, 1.0 - a + step/2, step):
                c = round(1.0 - a - b, 2)
                if c < -0.001:
                    continue
                c = max(0.0, c)
                pred = a * preds[0] + b * preds[1] + c * preds[2]
                mse = ((pred - y) ** 2).mean()
                if mse < best_mse:
                    best_mse = mse
                    best_w = [round(a, 2), round(b, 2), c]
    elif n == 4:
        step4 = 0.05
        for a in np.arange(0.0, 1.0 + step4/2, step4):
            for b in np.arange(0.0, 1.0 - a + step4/2, step4):
                for c in np.arange(0.0, 1.0 - a - b + step4/2, step4):
                    d = round(1.0 - a - b - c, 2)
                    if d < -0.001:
                        continue
                    d = max(0.0, d)
                    pred = a * preds[0] + b * preds[1] + c * preds[2] + d * preds[3]
                    mse = ((pred - y) ** 2).mean()
                    if mse < best_mse:
                        best_mse = mse
                        best_w = [round(a, 2), round(b, 2), round(c, 2), d]
    else:
        best_w = [1.0 / n] * n

    r2 = 1.0 - best_mse / np.var(y) if np.var(y) > 0 else 0.0
    print(f"  [{label}] optimized weights: {[f'{w:.2f}' for w in best_w]} (val R²={r2:.4f})")
    return best_w


def train_one(name, task, params, X_train, y_train, X_val, y_val,
              cat_features, sample_weight=None, loss_override=None):
    t0 = time.time()

    common = dict(
        depth=params["depth"],
        learning_rate=params["lr"],
        l2_leaf_reg=params["l2"],
        iterations=params["iterations"],
        random_seed=params.get("seed", 42),
        verbose=0,
        task_type="GPU",
        cat_features=cat_features if cat_features else None,
    )
    if params.get("boosting_type"):
        common["boosting_type"] = params["boosting_type"]
    if params.get("posterior_sampling"):
        common["posterior_sampling"] = params["posterior_sampling"]
    if params.get("rsm"):
        common["rsm"] = params["rsm"]
    if params.get("bagging_temperature"):
        common["bagging_temperature"] = params["bagging_temperature"]

    if task == "multiclass":
        mcls_kwargs = {}
        if params.get("no_class_weights"):
            pass
        else:
            mcls_kwargs["auto_class_weights"] = "Balanced"
        loss_fn = params.get("multiclass_loss", "MultiClass")
        model = CatBoostClassifier(
            **common,
            loss_function=loss_fn,
            eval_metric="TotalF1:average=Macro",
            **mcls_kwargs,
        )
    elif task == "binary":
        cw = params.get("class_weights", None)
        bin_kwargs = {}
        if cw:
            bin_kwargs["class_weights"] = cw
        else:
            bin_kwargs["auto_class_weights"] = "Balanced"
        model = CatBoostClassifier(
            **common,
            loss_function="Logloss",
            eval_metric="F1",
            **bin_kwargs,
        )
    elif task == "regression":
        loss_fn = loss_override or "RMSE"
        model = CatBoostRegressor(
            **common,
            loss_function=loss_fn,
            eval_metric="RMSE",
        )
    else:
        raise ValueError(f"Unknown task: {task}")

    patience = params.get("patience", 300)
    fit_kwargs = dict(eval_set=(X_val, y_val), early_stopping_rounds=patience)
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    model.fit(X_train, y_train, **fit_kwargs)
    best_iter = model.get_best_iteration() or params["iterations"]
    elapsed = time.time() - t0
    print(f"  [{name}] {task} best_iter={best_iter} ({elapsed:.1f}s)")
    return model, best_iter


def main():
    t0_total = time.time()
    cfg = load_config()

    BASE = {"depth": 6, "lr": 0.03, "l2": 10.0, "iterations": 2000, "patience": 300}

    HPARAMS = {
        "regime":     {**BASE, "lr": 0.05},
        "break_high": {**BASE},
        "break_low":  {**BASE},
        "range_size": {**BASE},
        "high_level": {**BASE},
        "low_level":  {**BASE},
    }

    df = pd.read_parquet(DATA_PATH)
    df, pe_features = derive_prediction_error_features(df)

    features = get_safe_features(df, cfg)
    features = features + [f for f in pe_features if f not in features]
    df, features = build_interactions(df, cfg, features)
    cat_features = [f for f in features if not pd.api.types.is_numeric_dtype(df[f])]

    df = df.sort_values(['day_date', 'session_idx']).reset_index(drop=True)
    df['_prev_range'] = df.groupby('day_date')['range_pct'].shift(1)
    df['_prev_model'] = df.groupby('day_date')['model'].shift(1)
    df['_range_ratio'] = df['range_pct'] / df['_prev_range'].clip(lower=0.01)
    df['_model_changed'] = df['model'] != df['_prev_model']
    df['_has_prev'] = df['_prev_range'].notna()

    year = pd.to_datetime(df["day_date"]).dt.year
    sp = cfg["split"]
    train_mask = year <= sp["train_end_year"]
    val_mask = (year >= sp["val_start_year"]) & (year <= sp["val_end_year"])
    test_mask = year >= sp["test_start_year"]

    print(f"[train] Features: {len(features)} ({len(pe_features)} structured PE features added)")
    print(f"[train] Architecture: 7.5-MIN BUDGET — decomposed range OLS (best known)")
    print(f"[train] Split: train<=2019, val=2020-2022, test>=2023")
    print(f"[train] Training {len(cfg['models'])} targets...")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "features": features,
        "cat_features": cat_features,
        "config": cfg,
        "models": {},
    }

    df['_mid_level'] = (df['next_high_std'] + df['next_low_std']) / 2
    df['_half_range'] = (df['next_high_std'] - df['next_low_std']) / 2

    # ── PHASE 1: Train binary targets ────────────────
    for name in ["break_high", "break_low"]:
        mcfg = cfg["models"][name]
        target_col = mcfg["target"]
        task = mcfg["task"]
        params = HPARAMS[name]

        valid = df[target_col].notna()
        t_mask = valid & train_mask
        v_mask = valid & val_mask

        X_train = prep_X(df.loc[t_mask], features, cat_features)
        X_val = prep_X(df.loc[v_mask], features, cat_features)
        y_train = df.loc[t_mask, target_col].astype(float)
        y_val = df.loc[v_mask, target_col].astype(float)

        if name == "break_low":
            # break_low: d6 (7.5-min budget)
            b_p = {**params, "seed": 99, "depth": 6,
                   "class_weights": {0.0: 0.8, 1.0: 1.5}}
            b_tw = compute_temporal_weights(df, t_mask)
            model, best_iter = train_one(
                f"{name}_d6", task, b_p,
                X_train, y_train, X_val, y_val, cat_features,
                sample_weight=b_tw)
            print(f"  [{name}] d6 (7.5-min budget)")
        else:
            # break_high: d8 only (d6 dropped — d8 gets 100% weight)
            b_p = {**params, "seed": 99, "depth": 8}
            model, best_iter = train_one(
                f"{name}_d8", task, b_p,
                X_train, y_train, X_val, y_val, cat_features)
            print(f"  [{name}] d8 only (optimal from prior experiments)")

        model.save_model(str(ARTIFACT_DIR / f"{name}.cbm"))
        meta["models"][name] = {
            "target": target_col, "task": task,
            "train_size": int(t_mask.sum()),
            "val_size": int(v_mask.sum()),
            "test_size": int((valid & test_mask).sum()),
            "best_iteration": best_iter,
        }

    # ── PHASE 2: Train regime ────────────────────────────────
    regime_cfg = cfg["models"]["regime"]
    target_col = regime_cfg["target"]
    params = HPARAMS["regime"]

    valid = df[target_col].notna()
    t_mask = valid & train_mask
    v_mask = valid & val_mask

    X_train = prep_X(df.loc[t_mask], features, cat_features)
    X_val = prep_X(df.loc[v_mask], features, cat_features)
    y_train = df.loc[t_mask, target_col]
    y_val = df.loc[v_mask, target_col]

    regime_temporal_w = compute_temporal_weights(df, t_mask)
    model, best_iter = train_one(
        "regime", "multiclass", params,
        X_train, y_train, X_val, y_val, cat_features,
        sample_weight=regime_temporal_w)

    model.save_model(str(ARTIFACT_DIR / "regime.cbm"))
    meta["models"]["regime"] = {
        "target": target_col, "task": "multiclass",
        "train_size": int(t_mask.sum()),
        "val_size": int(v_mask.sum()),
        "test_size": int((valid & test_mask).sum()),
        "best_iteration": best_iter,
    }

    # ── PHASE 3: range_size — d3+Huber (d6/d10 get 0% weight) ──────
    for name in ["range_size"]:
        mcfg = cfg["models"][name]
        target_col = mcfg["target"]
        task = mcfg["task"]
        params = HPARAMS[name]

        valid = df[target_col].notna() & np.isfinite(df[target_col].astype(float))
        t_mask = valid & train_mask
        v_mask = valid & val_mask

        X_train = prep_X(df.loc[t_mask], features, cat_features)
        X_val = prep_X(df.loc[v_mask], features, cat_features)
        y_train = df.loc[t_mask, target_col].astype(float)
        y_val = df.loc[v_mask, target_col].astype(float)

        # d3 RMSE (gets ~60% weight)
        p_shallow = {**params, "seed": 42, "depth": 3}
        m_shallow, it_shallow = train_one(
            f"{name}_d3", task, p_shallow,
            X_train, y_train, X_val, y_val, cat_features)

        # Huber d6
        p_huber = {**params, "seed": 55, "depth": 6}
        m_huber, it_huber = train_one(
            f"{name}_huber", task, p_huber,
            X_train, y_train, X_val, y_val, cat_features,
            loss_override="Huber:delta=1.0")

        opt_w = optimize_ensemble_weights(
            [m_shallow, m_huber], X_val, y_val, label=f"{name}_opt")
        model = sum_models([m_shallow, m_huber], weights=opt_w)
        range_size_model = model  # Save for target coupling in OLS
        best_iter = it_shallow
        print(f"  [{name}] d3+Huber: d3={it_shallow}, huber={it_huber}")

        model.save_model(str(ARTIFACT_DIR / f"{name}.cbm"))
        meta["models"][name] = {
            "target": target_col, "task": task,
            "train_size": int(t_mask.sum()),
            "val_size": int(v_mask.sum()),
            "test_size": int((valid & test_mask).sum()),
            "best_iteration": best_iter,
        }

    # ── PHASE 4: Decomposition for high/low ──────
    print("  [decomp] Training mid_level + half_range (speed-optimized)...")

    hl_params = HPARAMS["high_level"]
    valid_hl = (df['next_high_std'].notna() & df['next_low_std'].notna() &
                np.isfinite(df['next_high_std'].astype(float)) &
                np.isfinite(df['next_low_std'].astype(float)))

    t_mask_hl = valid_hl & train_mask
    v_mask_hl = valid_hl & val_mask

    X_train_hl = prep_X(df.loc[t_mask_hl], features, cat_features)
    X_val_hl = prep_X(df.loc[v_mask_hl], features, cat_features)

    # --- mid_level: d6 RMSE + Huber:delta=0.5 (tighter, more L1-like) ---
    y_mid_train = df.loc[t_mask_hl, '_mid_level'].astype(float)
    y_mid_val = df.loc[v_mask_hl, '_mid_level'].astype(float)

    mid_d6_p = {**hl_params, "seed": 77, "depth": 6}
    mid_d6, mid_d6_it = train_one(
        "mid_d6", "regression", mid_d6_p,
        X_train_hl, y_mid_train, X_val_hl, y_mid_val, cat_features)

    mid_huber_p = {**hl_params, "seed": 55, "depth": 6}
    mid_huber, mid_huber_it = train_one(
        "mid_huber", "regression", mid_huber_p,
        X_train_hl, y_mid_train, X_val_hl, y_mid_val, cat_features,
        loss_override="Huber:delta=1.0")

    mid_models = [mid_d6, mid_huber]

    mid_opt_w = optimize_ensemble_weights(
        mid_models, X_val_hl, y_mid_val, label="mid_opt")
    mid_model = sum_models(mid_models, weights=mid_opt_w)
    print(f"  [mid_level] d6+Huber: d6={mid_d6_it}, huber={mid_huber_it}")

    # --- half_range: d6 RMSE + Huber:delta=2.0 (wider, more L2-like for range) ---
    y_hr_train = df.loc[t_mask_hl, '_half_range'].astype(float)
    y_hr_val = df.loc[v_mask_hl, '_half_range'].astype(float)

    hr_d6_p = {**hl_params, "seed": 77, "depth": 6}
    hr_d6, hr_d6_it = train_one(
        "hr_d6", "regression", hr_d6_p,
        X_train_hl, y_hr_train, X_val_hl, y_hr_val, cat_features)

    hr_huber_p = {**hl_params, "seed": 55, "depth": 6}
    hr_huber, hr_huber_it = train_one(
        "hr_huber", "regression", hr_huber_p,
        X_train_hl, y_hr_train, X_val_hl, y_hr_val, cat_features,
        loss_override="Huber:delta=1.0")

    hr_models = [hr_d6, hr_huber]

    hr_opt_w = optimize_ensemble_weights(
        hr_models, X_val_hl, y_hr_val, label="hr_opt")
    hr_model = sum_models(hr_models, weights=hr_opt_w)
    print(f"  [half_range] d6+Huber: d6={hr_d6_it}, huber={hr_huber_it}")

    # Anchor decomposition: direct low model
    y_low_train = df.loc[t_mask_hl, 'next_low_std'].astype(float)
    low_direct_p = {**hl_params, "seed": 88, "depth": 6}
    low_direct, low_direct_it = train_one(
        "low_direct", "regression", low_direct_p,
        X_train_hl, y_low_train, X_val_hl,
        df.loc[v_mask_hl, 'next_low_std'].astype(float), cat_features)
    print(f"  [anchor] low_direct_d6={low_direct_it}")

    # Decomposed OLS: expose range_size sub-models individually
    # Instead of combined range_size_model, give OLS rng_d3 and rng_hub separately
    # OLS can weight them independently for high vs low targets
    all_models = mid_models + hr_models + [low_direct, m_shallow, m_huber]
    all_preds = [m.predict(X_val_hl).flatten() for m in all_models]
    y_high_val = df.loc[v_mask_hl, 'next_high_std'].astype(float).values
    y_low_val = df.loc[v_mask_hl, 'next_low_std'].astype(float).values

    A = np.column_stack(all_preds)
    model_names = ["mid_d6", "mid_hub", "hr_d6", "hr_hub", "low_dir", "rng_d3", "rng_hub"]

    # OLS for high_level
    high_w, _, _, _ = np.linalg.lstsq(A, y_high_val, rcond=None)
    high_pred = A @ high_w
    high_r2 = 1.0 - ((high_pred - y_high_val)**2).mean() / np.var(y_high_val)
    w_str = ','.join(f'{n}={w:.3f}' for n, w in zip(model_names, high_w))
    print(f"  [high_ols] {w_str} (val R²={high_r2:.4f})")

    # OLS for low_level
    low_w, _, _, _ = np.linalg.lstsq(A, y_low_val, rcond=None)
    low_pred = A @ low_w
    low_r2 = 1.0 - ((low_pred - y_low_val)**2).mean() / np.var(y_low_val)
    w_str = ','.join(f'{n}={w:.3f}' for n, w in zip(model_names, low_w))
    print(f"  [low_ols] {w_str} (val R²={low_r2:.4f})")

    # OLS for high_level
    high_w, _, _, _ = np.linalg.lstsq(A, y_high_val, rcond=None)
    high_pred = A @ high_w
    high_r2 = 1.0 - ((high_pred - y_high_val)**2).mean() / np.var(y_high_val)
    w_str = ','.join(f'{n}={w:.3f}' for n, w in zip(model_names, high_w))
    print(f"  [high_ols] {w_str} (val R²={high_r2:.4f})")

    # OLS for low_level
    low_w, _, _, _ = np.linalg.lstsq(A, y_low_val, rcond=None)
    low_pred = A @ low_w
    low_r2 = 1.0 - ((low_pred - y_low_val)**2).mean() / np.var(y_low_val)
    w_str = ','.join(f'{n}={w:.3f}' for n, w in zip(model_names, low_w))
    print(f"  [low_ols] {w_str} (val R²={low_r2:.4f})")

    high_model = sum_models(all_models, weights=high_w.tolist())
    low_model = sum_models(all_models, weights=low_w.tolist())
    print(f"  [decomp] Decomposed OLS: mid+hr + low_dir + rng_d3 + rng_hub")

    high_model.save_model(str(ARTIFACT_DIR / "high_level.cbm"))
    low_model.save_model(str(ARTIFACT_DIR / "low_level.cbm"))

    for lvl_name, lvl_target in [("high_level", "next_high_std"), ("low_level", "next_low_std")]:
        meta["models"][lvl_name] = {
            "target": lvl_target,
            "task": "regression",
            "train_size": int(t_mask_hl.sum()),
            "val_size": int(v_mask_hl.sum()),
            "test_size": int((valid_hl & test_mask).sum()),
            "best_iteration": mid_d6_it,
        }

    joblib.dump(meta, ARTIFACT_DIR / "experiment_meta.joblib")
    elapsed = time.time() - t0_total
    print(f"[train] All models saved ({elapsed:.1f}s) — budget: 450s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
