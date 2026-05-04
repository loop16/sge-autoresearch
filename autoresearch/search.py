#!/usr/bin/env python3
"""
SGE AutoResearch: Overnight Bayesian Search

Phase 1: Optimize each model independently (find best params per target)
Phase 2: Joint optimization with best-known starting points
Phase 3: Feature source / interaction search

SCORE= uses VALIDATION (2020-2022). Test (2023-2026) is monitored but never drives tuning.

Usage:
    python3 autoresearch/search.py                   # default: 8 hours
    python3 autoresearch/search.py --hours 12         # 12 hours
    python3 autoresearch/search.py --phase 1          # phase 1 only
    python3 autoresearch/search.py --single regime    # optimize one model only
"""
import argparse
import copy
import json
import subprocess
import sys
import time
import yaml
from datetime import datetime
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "experiment.yaml"
BEST_SCORE_FILE = ROOT / "experiments" / "best_score.txt"
EXPERIMENTS_DIR = ROOT / "experiments"
SEARCH_LOG = EXPERIMENTS_DIR / "search_log.jsonl"


def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def save_config(cfg):
    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)


def get_best_score():
    if BEST_SCORE_FILE.exists():
        return float(BEST_SCORE_FILE.read_text().strip())
    return 0.0


def save_best_score(score):
    BEST_SCORE_FILE.write_text(f"{score:.6f}\n")


def run_experiment():
    """Run train + evaluate, return (val_score, test_score) or (None, None)."""
    try:
        r = subprocess.run(
            [sys.executable, str(ROOT / "autoresearch" / "train.py")],
            capture_output=True, text=True, timeout=600, cwd=str(ROOT),
        )
        if r.returncode != 0:
            print(f"  TRAIN FAILED: {r.stderr[-300:]}")
            return None, None

        r = subprocess.run(
            [sys.executable, str(ROOT / "autoresearch" / "evaluate.py")],
            capture_output=True, text=True, timeout=120, cwd=str(ROOT),
        )
        if r.returncode != 0:
            print(f"  EVAL FAILED: {r.stderr[-300:]}")
            return None, None

        val_score = test_score = None
        for line in r.stdout.split("\n"):
            if line.startswith("SCORE="):
                val_score = float(line.split("=")[1])
            elif line.startswith("TEST_SCORE="):
                test_score = float(line.split("=")[1])

        return val_score, test_score

    except subprocess.TimeoutExpired:
        print("  TIMEOUT")
        return None, None
    except Exception as e:
        print(f"  ERROR: {e}")
        return None, None


# =========================================================================
# Phase 1: Independent per-model optimization
# =========================================================================
def suggest_single_model(trial, cfg, model_name):
    """Suggest hyperparams for a single model, leave others unchanged."""
    cfg = copy.deepcopy(cfg)
    mcfg = cfg["models"][model_name]
    p = f"{model_name}_"

    mcfg["depth"] = trial.suggest_int(p + "depth", 4, 10)
    mcfg["learning_rate"] = trial.suggest_float(p + "lr", 0.005, 0.12, log=True)
    mcfg["l2_leaf_reg"] = trial.suggest_float(p + "l2", 0.5, 60.0, log=True)
    mcfg["iterations"] = trial.suggest_int(p + "iter", 400, 3500, step=100)

    if mcfg["task"] == "multiclass":
        outside_w = trial.suggest_float(p + "outside_w", 1.0, 5.0)
        mcfg["class_weights"]["OUTSIDE"] = round(outside_w, 2)
        # Also try tuning INSIDE weight
        inside_w = trial.suggest_float(p + "inside_w", 0.5, 2.5)
        mcfg["class_weights"]["INSIDE"] = round(inside_w, 2)

    return cfg


def run_single_model_search(model_name, n_trials, timeout_s):
    """Optimize one model's hyperparameters independently."""
    print(f"\n{'='*70}")
    print(f"Phase 1: Optimizing [{model_name}] independently ({n_trials} trials)")
    print(f"{'='*70}")

    db_path = EXPERIMENTS_DIR / "optuna_study.db"
    study_name = f"sge_{model_name}"
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{db_path}",
        direction="maximize",
        sampler=TPESampler(seed=42, n_startup_trials=10),
        load_if_exists=True,
    )

    base_cfg = load_config()

    def objective(trial):
        cfg = suggest_single_model(trial, base_cfg, model_name)
        save_config(cfg)
        val_score, test_score = run_experiment()

        if val_score is None:
            return 0.0

        best_so_far = get_best_score()
        if val_score > best_so_far:
            save_best_score(val_score)
            with open(EXPERIMENTS_DIR / "best_config.yaml", "w") as f:
                yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)
            for name in cfg["models"]:
                src = ROOT / "artifacts" / f"{name}.cbm"
                dst = ROOT / "artifacts" / f"best_{name}.cbm"
                if src.exists():
                    dst.write_bytes(src.read_bytes())
            tag = "***NEW BEST***"
        else:
            tag = ""

        log_entry = {
            "trial": trial.number, "phase": 1, "target_model": model_name,
            "val_score": round(val_score, 6),
            "test_score": round(test_score, 6) if test_score else None,
            "best": round(max(val_score, best_so_far), 6),
            "params": {k: trial.params[k] for k in trial.params},
            "timestamp": datetime.now().isoformat(),
        }
        with open(SEARCH_LOG, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        print(f"  T{trial.number}: val={val_score:.4f} test={test_score:.4f if test_score else 'N/A':>6} {tag}")
        return val_score

    study.optimize(objective, n_trials=n_trials, timeout=timeout_s)

    # Restore best config
    best_cfg_path = EXPERIMENTS_DIR / "best_config.yaml"
    if best_cfg_path.exists():
        import shutil
        shutil.copy(best_cfg_path, CONFIG_PATH)

    return study


# =========================================================================
# Phase 2: Joint optimization
# =========================================================================
def suggest_joint(trial, cfg):
    """Suggest hyperparams for ALL models + feature source."""
    cfg = copy.deepcopy(cfg)

    source = trial.suggest_categorical("feature_source", ["elite_100_refined.txt", "all"])
    cfg["feature_policy"]["source"] = source

    for name in cfg["models"]:
        mcfg = cfg["models"][name]
        p = f"{name}_"

        mcfg["depth"] = trial.suggest_int(p + "depth", 4, 10)
        mcfg["learning_rate"] = trial.suggest_float(p + "lr", 0.005, 0.12, log=True)
        mcfg["l2_leaf_reg"] = trial.suggest_float(p + "l2", 0.5, 60.0, log=True)
        mcfg["iterations"] = trial.suggest_int(p + "iter", 400, 3500, step=100)

        if mcfg["task"] == "multiclass":
            mcfg["class_weights"]["OUTSIDE"] = round(
                trial.suggest_float(p + "outside_w", 1.0, 5.0), 2)
            mcfg["class_weights"]["INSIDE"] = round(
                trial.suggest_float(p + "inside_w", 0.5, 2.5), 2)

    return cfg


def run_joint_search(n_trials, timeout_s):
    """Optimize all models jointly."""
    print(f"\n{'='*70}")
    print(f"Phase 2: Joint optimization ({n_trials} trials)")
    print(f"{'='*70}")

    db_path = EXPERIMENTS_DIR / "optuna_study.db"
    study = optuna.create_study(
        study_name="sge_joint",
        storage=f"sqlite:///{db_path}",
        direction="maximize",
        sampler=TPESampler(seed=42, n_startup_trials=15),
        load_if_exists=True,
    )

    base_cfg = load_config()

    def objective(trial):
        cfg = suggest_joint(trial, base_cfg)
        save_config(cfg)
        val_score, test_score = run_experiment()

        if val_score is None:
            return 0.0

        best_so_far = get_best_score()
        if val_score > best_so_far:
            save_best_score(val_score)
            with open(EXPERIMENTS_DIR / "best_config.yaml", "w") as f:
                yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)
            for name in cfg["models"]:
                src = ROOT / "artifacts" / f"{name}.cbm"
                dst = ROOT / "artifacts" / f"best_{name}.cbm"
                if src.exists():
                    dst.write_bytes(src.read_bytes())
            tag = "***NEW BEST***"
        else:
            tag = ""

        log_entry = {
            "trial": trial.number, "phase": 2,
            "val_score": round(val_score, 6),
            "test_score": round(test_score, 6) if test_score else None,
            "best": round(max(val_score, best_so_far), 6),
            "feature_source": cfg["feature_policy"]["source"],
            "timestamp": datetime.now().isoformat(),
        }
        with open(SEARCH_LOG, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        print(f"  T{trial.number}: val={val_score:.4f} test={test_score:.4f if test_score else 'N/A':>6} "
              f"feat={source} {tag}")
        return val_score

    study.optimize(objective, n_trials=n_trials, timeout=timeout_s)

    best_cfg_path = EXPERIMENTS_DIR / "best_config.yaml"
    if best_cfg_path.exists():
        import shutil
        shutil.copy(best_cfg_path, CONFIG_PATH)

    return study


# =========================================================================
# Main
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="SGE Overnight Search")
    parser.add_argument("--hours", type=float, default=8, help="Total hours to run")
    parser.add_argument("--phase", type=int, default=None, help="Run specific phase only (1 or 2)")
    parser.add_argument("--single", type=str, default=None,
                        help="Optimize single model (regime, break_high, break_low, range_size, high_level, low_level)")
    args = parser.parse_args()

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    total_seconds = args.hours * 3600
    best_before = get_best_score()

    print(f"SGE Overnight Search")
    print(f"  Total budget: {args.hours} hours")
    print(f"  Best score: {best_before:.6f}")
    print(f"  Start: {datetime.now().isoformat()}")

    if args.single:
        # Single model mode
        run_single_model_search(args.single, n_trials=500, timeout_s=total_seconds)

    elif args.phase == 1:
        # Phase 1 only: independent per-model
        models = list(load_config()["models"].keys())
        per_model_time = total_seconds / len(models)
        for name in models:
            run_single_model_search(name, n_trials=80, timeout_s=per_model_time)

    elif args.phase == 2:
        # Phase 2 only: joint
        run_joint_search(n_trials=300, timeout_s=total_seconds)

    else:
        # Full run: Phase 1 (60% of time) then Phase 2 (40%)
        phase1_time = total_seconds * 0.6
        phase2_time = total_seconds * 0.4

        # Phase 1: independent optimization
        models = list(load_config()["models"].keys())
        per_model_time = phase1_time / len(models)
        for name in models:
            run_single_model_search(name, n_trials=60, timeout_s=per_model_time)

        # Phase 2: joint search starting from phase 1 best
        run_joint_search(n_trials=200, timeout_s=phase2_time)

    best_after = get_best_score()
    print(f"\n{'='*70}")
    print(f"SEARCH COMPLETE")
    print(f"  Score: {best_before:.6f} -> {best_after:.6f} ({best_after - best_before:+.6f})")
    print(f"  End: {datetime.now().isoformat()}")
    print(f"{'='*70}")

    # Final eval with best config
    print("\nRunning final evaluation with best config...")
    subprocess.run(
        [sys.executable, str(ROOT / "autoresearch" / "train.py")],
        cwd=str(ROOT),
    )
    subprocess.run(
        [sys.executable, str(ROOT / "autoresearch" / "evaluate.py")],
        cwd=str(ROOT),
    )


if __name__ == "__main__":
    main()
