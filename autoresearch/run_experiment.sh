#!/usr/bin/env bash
# ============================================================
# SGE AutoResearch: Single Experiment Runner
# Usage: bash autoresearch/run_experiment.sh
#
# Steps:
#   1. Train model from config/experiment.yaml
#   2. Evaluate on test set
#   3. Extract SCORE= line
#   4. Compare to best known score
#   5. If improved → record + keep. If not → revert config.
# ============================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

BEST_SCORE_FILE="experiments/best_score.txt"
CONFIG_FILE="config/experiment.yaml"
CONFIG_BACKUP="experiments/.config_backup.yaml"

# Initialize best score if not present
if [ ! -f "$BEST_SCORE_FILE" ]; then
    echo "0.000000" > "$BEST_SCORE_FILE"
fi

BEST_SCORE=$(cat "$BEST_SCORE_FILE")

echo "============================================================"
echo "SGE AutoResearch: Experiment Runner"
echo "============================================================"
echo "  Best score so far: $BEST_SCORE"
echo ""

# Backup current config before run
cp "$CONFIG_FILE" "$CONFIG_BACKUP"

# --- Step 1: Train ---
echo "[1/3] Training..."
python3 autoresearch/train.py
if [ $? -ne 0 ]; then
    echo "TRAIN FAILED — reverting config"
    cp "$CONFIG_BACKUP" "$CONFIG_FILE"
    exit 1
fi

# --- Step 2: Evaluate ---
echo ""
echo "[2/3] Evaluating..."
EVAL_OUTPUT=$(python3 autoresearch/evaluate.py)
echo "$EVAL_OUTPUT"

# --- Step 3: Extract score ---
NEW_SCORE=$(echo "$EVAL_OUTPUT" | grep '^SCORE=' | head -1 | cut -d= -f2)
if [ -z "$NEW_SCORE" ]; then
    echo "ERROR: Could not extract SCORE from evaluation output"
    cp "$CONFIG_BACKUP" "$CONFIG_FILE"
    exit 1
fi

echo ""
echo "[3/3] Comparing scores..."
echo "  Previous best: $BEST_SCORE"
echo "  New score:     $NEW_SCORE"

# Compare (using python for float comparison)
IMPROVED=$(python3 -c "print(1 if float('$NEW_SCORE') > float('$BEST_SCORE') else 0)")

if [ "$IMPROVED" = "1" ]; then
    echo ""
    echo "  >>> IMPROVED! Keeping changes. <<<"
    echo "$NEW_SCORE" > "$BEST_SCORE_FILE"

    # Copy model as new best
    cp artifacts/experiment_model.cbm "artifacts/best_model.cbm" 2>/dev/null || true
    cp artifacts/experiment_meta.joblib "artifacts/best_meta.joblib" 2>/dev/null || true

    echo "  Best score updated to $NEW_SCORE"
else
    echo ""
    echo "  >>> NO IMPROVEMENT. Reverting config. <<<"
    cp "$CONFIG_BACKUP" "$CONFIG_FILE"
    echo "  Config reverted to previous best."
fi

echo ""
echo "============================================================"
echo "Done."
echo "============================================================"
