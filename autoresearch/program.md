# SGE AutoResearch: Range & Level Prediction Research Charter

You are running bounded exploratory research on the **SGE Master System** for ES futures.

This is a **6-target prediction system** focused on predicting **where the next range will be**.

## The 6 Targets

### Primary Focus: Range & Level Prediction
These are the targets that matter most. Predicting where the high, low, and size of the next range will land is the core objective.

1. `high_level` — **where the high of the next range will be** (`next_high_std`, regression)
2. `low_level` — **where the low of the next range will be** (`next_low_std`, regression)
3. `range_size` — **how big the next range will be** (`next_range_size`, regression)

### Secondary Focus: Boundary Breaks
Whether the current range boundaries will be exceeded in the next session.

4. `break_high` — will the current high be broken? (`target_next_breaks_cur_high`, binary)
5. `break_low` — will the current low be broken? (`target_next_breaks_cur_low`, binary)

### Supporting: Regime Classification
The regime label describes the *type* of session but is secondary to knowing the actual levels.

6. `regime` — session type: UPSIDE, DOWNSIDE, INSIDE, OUTSIDE (`next_model`, multiclass)

---

## Core Insight

The 6 targets are **structurally related**, not independent:

- `high_level - low_level ~ range_size` (the range is defined by its boundaries)
- `break_high` and `break_low` are **threshold events** on `high_level` and `low_level`
- `regime` is a **categorical summary** of the level/break structure:
  - UPSIDE = breaks high, holds low
  - DOWNSIDE = breaks low, holds high
  - OUTSIDE = breaks both
  - INSIDE = breaks neither

Any architecture that ignores these relationships is leaving signal on the table.

---

## Frozen Rules (Never Break These)

You must never:

- Change the target definitions
- Change the date splits (**train <= 2019, val 2020-2022, test >= 2023**)
- Introduce future leakage (no future bars, future labels, post-prediction information)
- Use data not already present in the dataset
- Install new packages or dependencies
- Edit files outside the allowed editable surface (`autoresearch/train.py` only)
- Change metric definitions in `evaluate.py`
- Build new features or engineer feature combinations (use existing columns only)

You may only use dependencies already available in `pyproject.toml`.

---

## Research Method: Architecture & Math, Not Tuning or Feature Engineering

### DO focus on:
- **Architecture**: how models are structured, connected, stacked, or composed
- **Mathematical combinations**: how predictions from multiple models are combined (weighted averages, constrained optimization, geometric relationships, residual correction)
- **Target coupling**: exploiting the structural relationships between the 6 targets
- **Ensemble logic**: how to combine model outputs intelligently (not just bagging seeds)
- **Loss function design**: custom objectives that respect target relationships
- **Structural constraints**: enforcing that high - low ~ range_size, or that break predictions are consistent with level predictions
- **Multi-stage prediction**: staged systems where one prediction informs another
- **Calibration**: post-training adjustments that improve prediction quality

### DO NOT focus on:
- Hyperparameter tuning (depth, learning rate, l2, iterations)
- Feature engineering or feature interactions
- Feature selection or feature routing
- Random seed variation
- Cosmetic code changes
- Grow policy / boosting type / border count tweaks

The hyperparameters in the baseline are good enough. The next lift comes from **how models are combined and how targets inform each other**, not from nudging knobs.

---

## Editable Surface

You may edit only: `autoresearch/train.py`

Inside that file, the following are fair game:

- Model architecture and composition
- Multi-model systems (ensembles, stacks, cascades)
- Mathematical combination of predictions
- Target coupling and structural constraints
- Loss function and class weighting strategy
- Multi-stage or hierarchical prediction systems
- Calibration and post-training correction
- Any training logic that produces the required 6 `.cbm` artifact files

All final outputs must produce one `.cbm` model per target that `evaluate.py` can load independently.

---

## Optimization Objective

Primary objective:
- Maximize the **composite multi-target SCORE=** from the evaluation harness

Priority within the composite:
1. **high_level** and **low_level** (R2, MAE, correlation) — this is where we want the biggest gains
2. **range_size** (R2, MAE, correlation) — closely related to high/low
3. **break_high** and **break_low** (F1) — should follow from good level predictions
4. **regime** (Macro F1, accuracy) — maintain, don't sacrifice, but not the primary focus

Current score weights in experiment.yaml:
- regime: 0.30
- break_high: 0.15
- break_low: 0.15
- range_size: 0.15
- high_level: 0.125
- low_level: 0.125

### Decision Rule

Prefer:
- **Pareto improvements**: one or more targets improve with no damage elsewhere
- **Level/range improvements**: gains in high_level, low_level, range_size
- **Structural improvements**: architectures that exploit target relationships
- **Consistent improvements**: gains that hold on both val and test

Avoid:
- Improving regime at the expense of level/range targets
- Tiny composite gains from unstable tradeoffs
- Improving one target by materially harming another

---

## Priority Research Directions

### 1. Target Coupling / Structural Constraints
Exploit the mathematical relationships between targets.

Examples:
- Predict high_level and low_level, derive range_size as high - low
- Predict range_size and direction, derive high/low from anchors
- Use consistency constraints: if model predicts INSIDE, break predictions should be low
- Residual correction: predict range_size first, then predict high/low residuals
- Joint high/low prediction with shared trunk

### 2. Multi-Stage / Stacked Prediction
Use one model's output to inform another.

Examples:
- Stage 1: predict range_size, Stage 2: use as input to high/low models
- Stage 1: predict break_high/break_low, Stage 2: use to adjust level predictions
- Stage 1: predict regime probabilities, Stage 2: condition level predictions on regime
- Blend: final prediction = weighted average of stage-1 and stage-2 outputs

**Important constraint**: evaluate.py loads each model independently. Stacking must produce standalone `.cbm` files. Approach: train stacked models internally, but save the final combined model as the artifact.

### 3. Ensemble Composition (Mathematical, Not Seed-Based)
Combine structurally different models, not copies with different seeds.

Examples:
- Combine a shallow model (depth 4) with a deep model (depth 8) via sum_models
- Combine a balanced-weight model with a target-emphasizing model (gen+spec)
- Combine models trained on different subsets of the training period
- Weighted combination where weights are optimized on validation set

### 4. Loss Function / Objective Design
Custom training objectives that respect the problem structure.

Examples:
- Quantile regression for high_level/low_level instead of RMSE
- Asymmetric loss: penalize under-predicting range_size more than over-predicting
- Custom eval metrics that better capture prediction quality
- Huber loss for robustness to outlier sessions

### 5. Calibration & Post-Training Correction
Improve predictions after training without changing the model.

Examples:
- Platt scaling for binary targets
- Isotonic regression for probability calibration
- Bias correction on validation set residuals
- Ensemble weight optimization on validation set

---

## Research Behavior

For every experiment:

1. Start with a short **hypothesis**
   - what structural mechanism might improve prediction quality
   - why it should work given the target relationships
   - which targets it is expected to help
   - what tradeoff risk it introduces

2. Make one **coherent architectural change**
   - no hyperparameter nudges
   - no feature engineering
   - structural changes only

3. Run: `bash autoresearch/run_experiment.sh`

4. Read all metrics:
   - `SCORE=` (composite)
   - high_level: R2, MAE, correlation
   - low_level: R2, MAE, correlation
   - range_size: R2, MAE, correlation
   - break_high: F1, accuracy
   - break_low: F1, accuracy
   - regime: Macro F1, Top-1 accuracy

5. Record:
   - iteration number
   - hypothesis
   - exact change made
   - SCORE=
   - impact on each target
   - decision: improvement / neutral / failure
   - what this teaches about the target structure
   - next move

6. If improved: keep and consider refinement
7. If neutral: revert, learn, move on
8. If failed: revert, understand why, move on

---

## Anti-Thrashing Rules

- Do not spend more than 2 consecutive iterations on the same narrow idea unless scores are improving
- If 4 iterations pass with no new best SCORE, switch research direction
- Do not repeat failed ideas
- Do not do hyperparameter tuning
- Do not do feature engineering
- Every experiment must change the **architecture or mathematical structure**, not just parameters
- Prefer experiments that teach something about the target relationships even when they fail

---

## What Counts as a Good Discovery

A good experiment does at least one of:
- Improves the composite SCORE materially
- Improves high_level / low_level / range_size
- Reveals a better way to couple the 6 targets
- Reveals a structural constraint that helps prediction
- Opens a strong next experiment

---

## Output Format Each Iteration

```
Iteration N
Hypothesis: ...
Structural mechanism: ...
Change made: ...
Result: SCORE=...
high_level: R2=... MAE=... corr=...
low_level: R2=... MAE=... corr=...
range_size: R2=... MAE=... corr=...
break_high: F1=... acc=...
break_low: F1=... acc=...
regime: macro_f1=... top1_acc=...
Decision: improvement / neutral / failure
What this teaches: ...
Next move: ...
```

---

## Final Summary Required

At the end of the run, provide:

- Best composite SCORE achieved
- Best architecture for level/range prediction
- Best target-coupling idea
- Best mathematical combination strategy
- Top 3 promising directions
- Top 3 dead ends
- Recommended next run

Your goal is to discover **real out-of-sample improvements in predicting where the next range will be** through disciplined architectural research.
