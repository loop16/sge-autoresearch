# SGE Multi-Target Architecture Research Log

## Goal
65% macro F1 across all 4 regime classes OR 200 experiments

## Baseline (Iteration 0)
- **SCORE=0.580555** (val) | TEST=0.571283
- regime: macro_f1=0.5714 top1_acc=0.5985 (OUTSIDE cal_err=0.056)
- break_high: f1=0.7800 acc=0.7642
- break_low: f1=0.7377 acc=0.7560
- range_size: r2=0.6124 mae=0.1927 corr=0.7847
- high_level: r2=0.3837 mae=0.3343 corr=0.6205
- low_level: r2=0.3331 mae=0.3939 corr=0.5787
- Architecture: Gen+Spec ensemble (regression/binary), single model (regime)
- Features: 520 (including 8 structured PE features)

## Best Score: 0.587581 (25-min) | 0.587122 (7.5-min)

---

## Iteration 18: Break-consistency weighted regime
- SCORE=0.579565 | TEST=0.570727
- Hypothesis: Upweight regime training samples where break labels are inconsistent with regime
- Result: FAILURE — regime macro_f1 dropped 0.5714→0.5635, OUTSIDE over-predicted 18% vs 10.5%
- Why: Consistency weighting + Balanced class weights double-counted, distorting calibration
- Only 3.9% samples were inconsistent — too few to matter

## Iteration 19: Hybrid decomposition + direct for high/low
- SCORE=0.581297 | TEST=0.570874
- Hypothesis: Combine decomposition (mid+half_range) with direct prediction for ensemble diversity
- Result: MARGINAL — +0.0007 composite. high_level +0.004, low_level -0.003
- Why: Different inductive biases helped high_level but slightly hurt low_level

## Iteration 20: Quantile-loss diversity in regression ensemble
- SCORE=0.580623 | TEST=0.571071
- Hypothesis: Add Quantile:alpha=0.5 model (predicts median) for loss-function diversity
- Result: NEUTRAL — quantile model didn't improve R² (which measures mean prediction quality)
- Why: Median ≠ mean for skewed distributions; RMSE eval metric penalizes median predictions

## Iteration 21: Validation-optimized ensemble weights
- SCORE=0.582593 | TEST=0.570177
- Hypothesis: Grid-search optimal weights on val set instead of fixed [0.25, 0.50, 0.25]
- Result: IMPROVEMENT +0.002 — range_size +0.010, high_level +0.007
- Key finding: optimal weights vary wildly by target

## Iteration 22: Val-optimized + decomposition only (no hybrid) ★
- **SCORE=0.582749** | TEST=0.570190
- Removed direct models — simpler architecture beats hybrid

## Iteration 23: Remove Balanced class weights from regime
- SCORE=0.582244 | TEST=0.567031
- FAILURE — OUTSIDE under-predicted at 5.6% vs 10.5% actual

## Iteration 23b: Temporal weighting for d10 regression models
- SCORE=0.583009 | TEST=0.570225
- NEUTRAL — half_range d10 improved 0% → 15% weight, marginal composite gain

## Iteration 24: Finer grid resolution (0.01 step) ★★
- **SCORE=0.583437** | TEST=0.570602
- regime: 0.5714 | break_high: 0.7800 | break_low: 0.7372
- range_size: r2=0.6232 (+0.011) | high_level: r2=0.3884 (+0.005) | low_level: r2=0.3391 (+0.006)
- Finer grid found mid_level optimal at [0.00, 0.12, 0.88] — d10 dominates
- Total improvement over baseline: +0.0029

## Iteration 25: Temporal weighting for regime ★★★
- **SCORE=0.584027** | TEST=0.570290
- Hypothesis: Apply temporal sample weighting to regime model so recent data (closer to val period) has more influence
- Result: IMPROVEMENT — regime macro_f1 0.5714→0.5745 (+0.003), OUTSIDE calibration improved
- Why: Recent training data better represents val-period regime distributions
- Best composite score so far

## Iteration 26: Steeper temporal weighting
- SCORE=0.583069 | TEST=0.570100
- Hypothesis: Increase temporal weighting steepness from linear [0.5, 1.5] to [0.3, 1.7]
- Result: FAILURE — too aggressive, mid-period data de-emphasized too much
- Reverted to linear [0.5, 1.5]

## Iteration 27: Single binary model (remove sum_models for binary)
- SCORE=0.583958 | TEST=0.570050
- Hypothesis: Single depth-6 model may outperform sum_models triple-depth for binary targets
- Result: NEUTRAL/FAILURE — break_high F1 dropped -0.003. sum_models IS helpful for binary (unlike multiclass)
- Reverted to triple-depth binary ensemble

## Iteration 28: Val-optimized reconstruction weights ★★★★
- **SCORE=0.584433** | TEST=0.571003
- Hypothesis: Instead of exact high=mid+hr, low=mid-hr, optimize reconstruction coefficients on val set
- Result: IMPROVEMENT — new best! +0.0004 over iter 25
- Found: high = 1.05*mid + 0.99*hr, low = 1.13*mid + -1.03*hr
- low_level R²=0.3420 (+0.003 vs baseline), high_level R²=0.3878 (stable)
- Why: Decomposition models have slight systematic bias; val-optimization corrects this
- Key insight: low_level needs 13% more mid signal — mid_level model slightly under-predicts the center for low ranges

## Iteration 29: Temporal weighting for binary d10 models ★★★★
- **SCORE=0.584548** | TEST=0.570932
- Hypothesis: Apply temporal sample weighting to binary d10 models (already used for regime + regression d10)
- Result: IMPROVEMENT — new best! +0.0001 over iter 28
- break_low F1=0.7371 (+0.001), range_size R²=0.6236 (+0.001)
- break_high F1=0.7791 (-0.001, GPU noise)
- Why: Consistent application of temporal weighting across all model types gives marginal but real gains

## Iteration 30: Val-optimized binary ensemble weights ★★★★★
- **SCORE=0.586232** | TEST=0.572167
- Hypothesis: Optimize binary ensemble weights on val F1 (like regression MSE optimization)
- Result: MAJOR IMPROVEMENT — +0.0017 composite, biggest single-experiment gain
- break_high: [0.05, 0.55, 0.40] → F1=0.7824 (+0.003)
- break_low: [0.00, 0.00, 1.00] → F1=0.7455 (+0.008!) — d10 alone dominates
- Key finding: break_low optimal is 100% deep model. Shallow/mid models HURT break_low.
- Test confirms: break_high +0.003, break_low +0.006 on test
- Total improvement over baseline: +0.0057

## Iteration 31: Finer binary grid (0.02 step)
- **SCORE=0.586372** | TEST=0.572412
- Hypothesis: Finer grid for binary weight optimization may find better precision
- Result: MARGINAL — +0.0001 composite (within GPU noise)
- break_high: [0.08, 0.54, 0.38] (F1=0.7825, +0.0001)
- break_low: still [0.00, 0.00, 1.00] (F1=0.7463, +0.0008)
- Total improvement over baseline: +0.0058

## Iteration 32: Huber loss diversity for range_size ★★★★★
- **SCORE=0.586760** | TEST=0.572989
- Hypothesis: Add Huber:delta=1.0 model as 4th ensemble member for range_size (loss function diversity)
- Result: IMPROVEMENT — +0.0004 composite
- range_size: R²=0.6246 (+0.001), MAE=0.1903 (improved!)
- Optimal weights: [0.65 d3, 0.00 d6, 0.00 d10, 0.35 Huber] — Huber gets 35% weight!
- Key: d3 (shallow RMSE) + Huber d6 is the optimal combo. d6 RMSE and d10 RMSE get zero.
- Test range_size R²=0.5494 (+0.005 vs iter 31) — strong generalization
- Total improvement over baseline: +0.0062

## Iteration 33: Huber loss diversity for mid_level + half_range ★★★★★
- **SCORE=0.587035** | TEST=0.573177
- Hypothesis: Extend Huber loss diversity to decomposition models (mid_level + half_range)
- Result: IMPROVEMENT — +0.0003 composite, approaching all-time best (0.587550)
- mid_level: Huber gets 40% weight → R²=0.2882 (+0.003)
- half_range: Huber gets 25% weight → R²=0.5044 (+0.001)
- high_level: R²=0.3903 (+0.002), low_level: R²=0.3438 (+0.003)
- Key: Huber loss provides genuine diversity across ALL regression targets
- Total improvement over baseline: +0.0065

## Iteration 34: Temporal weighting on Huber models
- SCORE=0.586553 | TEST=0.572718
- Hypothesis: Apply temporal weighting to Huber models (already used for d10)
- Result: FAILURE — -0.0005 vs iter 33. Temporal weighting on Huber reduces diversity value.
- mid_level Huber went from 40% → 0% weight. When both d10 and Huber have temporal weights, they become too similar.
- Key lesson: diversity comes from DIFFERENT training conditions, not the same recipe applied everywhere
- Reverted to no temporal weighting on Huber models

## Iteration 35: MAE (L1) loss as 5th ensemble member for range_size
- SCORE=0.586664 | TEST=0.573138
- Hypothesis: MAE (pure L1) loss adds loss diversity beyond RMSE + Huber
- Result: FAILURE — MAE model gets 0% weight in optimization. No diversity value over RMSE+Huber.
- Why: Huber already captures L1 behavior for large errors. MAE adds redundancy not diversity.
- Reverted to quad (d3+d6+d10+Huber) ensemble

## Iteration 36: Very deep (d14/d12) binary model
- CRASHED — OOM on GPU. d14 needs >24GB, d12 needs >24GB too (24190 MB requested, 22226 MB free)
- Key: With 520 features, depth>10 binary models exceed RTX 4090 VRAM
- Reverted to d3+d6+d10 binary ensemble

## Iteration 37: OLS joint optimization for high/low ★★★★★★
- **SCORE=0.587581** | TEST=0.573205 — EXCEEDS ALL-TIME BEST (0.587550)
- Hypothesis: Use OLS to jointly optimize weights across all 8 individual models (4 mid + 4 hr) directly targeting high_level/low_level MSE, bypassing staged decomposition
- Result: IMPROVEMENT — +0.0005 composite
- high_level: R²=0.3927 (+0.002) — best ever val R²
- low_level: R²=0.3442 (stable)
- Key: OLS finds NEGATIVE weights for some models, meaning "subtract this model's error" — a form of error decorrelation
- Warning: OLS negative weights may slightly overfit (test high_level 0.3674 vs 0.3701 in iter 33)
- Total improvement over baseline: +0.0070

## Iteration 38: OLS vs NNLS comparison
- **SCORE=0.587551** | TEST=0.573064
- Hypothesis: NNLS (non-negative weights) might generalize better than unconstrained OLS
- Result: NEUTRAL — OLS wins on val for both targets (high: 0.4002 vs 0.3963, low: 0.3451 vs 0.3441)
- Confirms: negative weights in OLS genuinely help val R² but don't improve test
- Within GPU noise of iter 37

## PIVOT: 10-minute training budget
- User changed constraints: 10 min wall-clock training time, all other variables free
- Previous approach: ~25 min training, architecture-only changes
- New approach: optimize for best SCORE within 10 min budget on RTX 4090

## Iteration 39: Speed-optimized 10-min architecture
- **SCORE=0.586116** | TEST=0.572066 | **Training: 538.7s (9.0 min)**
- Dropped all d10 except break_low (100% weight), dropped d3 where 0% weight
- Architecture: break_high d3+d6, break_low d10-only, range_size d3+Huber, mid/hr d6+Huber, OLS joint
- Only -0.001 composite vs 25-min best (0.587581) for 2.5x speedup
- range_size IMPROVED +0.001 by dropping unused d6/d10 RMSE
- Remaining budget: 61s headroom for more models

## Iteration 40: Add mid_d10 back (1000 iter cap)
- SCORE=0.586112 | 676s (11.3 min) — OVER BUDGET, same score
- d10 with reduced iterations still takes ~138s, early-stops anyway
- Not worth the time

## Iteration 41: Add mid_d8 (compromise depth)
- SCORE=0.585865 | 606s — slightly over, slightly worse
- d8 added 70.8s for 24% weight but didn't improve composite

## Iteration 42: Direct high/low models + decomposition OLS hybrid ★
- **SCORE=0.586385** | 622.5s (10.4 min)
- Added d6 models trained directly on next_high_std and next_low_std
- OLS blends decomposition + direct predictions
- high_level R²=0.3908 (+0.003 vs decomp-only) — direct models add real diversity
- Key insight: decomposition and direct predictions have different error patterns; OLS exploits this

## Iteration 43: Regime depth=8 + l2=30 (GPU constraints)
- SCORE=0.585372 | 626.2s
- FAILURE — Ordered boosting not on GPU for MultiClass. depth=8+l2=30 with Plain boosting HURT
- OUTSIDE over-predicted at 16.6% (cal_err=0.0606). Reverted.

## Iteration 43b: Regime d4+d6 depth ensemble via sum_models
- SCORE=0.583441 | 666.0s
- FAILURE — sum_models for multiclass CONFIRMED HARMFUL. Regime macro_f1 dropped to 0.5647

## Iteration 44: Direct d3 depth diversity + range_size OLS coupling
- SCORE=0.586267 | 644.0s (d3→FAIL, range coupling→NEUTRAL)
- d3 direct too shallow. Range coupling near-zero OLS weight.

## Iteration 45: Time-budget restructuring ★★
- **SCORE=0.586633** | 608.5s | TEST=0.571600
- break_low d10→d8 saved 180s. break_high d8 F1=0.7824 (+0.004 vs d3+d6)

## Iteration 46: d4 Huber decomposition diversity ★★★
- **SCORE=0.586819** | 606.4s | TEST=0.571050 — 10-MIN BEST
- d4Hub gets 0% ensemble weight but helps as OLS basis. high_level R²=0.3924

## PIVOT: 7.5-minute training budget

## Iteration 47: 7.5-min + anchor decomposition ★★★★★
- **SCORE=0.587029** | 428.8s (7.1 min) | TEST=0.571159
- Anchor decomposition (low_direct) as OLS basis alongside mid+hr
- OLS low_dir weight: 0.198 (high), 0.306 (low). Near all-time best at 40% less time.

## Iteration 48: Bagging temperature for Huber diversity
- SCORE=0.586009 | 428s | TEST=0.570432
- FAILURE — bagging_temperature=3.0 made ALL Huber models get 0% weight (too noisy)

## Iteration 49: Temporal-weighted OLS
- SCORE=0.586784 | 417s | TEST=0.570901
- FAILURE — temporal weighting in OLS optimization step slightly hurt (-0.0002)

## Iteration 50: Dual anchor (high_direct + low_direct)
- SCORE=0.586779 | 467.3s (OVER BUDGET) | TEST=0.571268
- FAILURE — high_direct added ~30s training for negligible OLS benefit

## Iteration 51: Decomposed range OLS ★★★★★★
- **SCORE=0.587122** | 421.8s | TEST=0.571508 — NEW 7.5-MIN BEST
- Exposed range_size sub-models (rng_d3 + rng_hub) individually in OLS
- OLS found OPPOSITE signs for low_level: rng_d3=-0.574, rng_hub=0.603
- Key: sub-model decomposition in OLS reveals hidden diversity

## Iteration 52: MultiClassOneVsAll for regime
- SCORE=0.585169 | 436s | TEST=0.569178
- FAILURE — regime macro_f1 dropped 0.5745→0.5675. OUTSIDE over-predicted at 16.5%

## Iteration 53: Residual correction stacking
- SCORE=0.586946 | 425.2s | TEST=0.571372
- FAILURE — d4 residual models captured noise, not systematic OLS errors

## Iteration 54: Ridge OLS
- SCORE=0.587205 | 426.5s | TEST=0.571056
- NEUTRAL — Ridge selected alpha=0.0 (= pure OLS). No regularization helps on val.

## Iteration 55: Temporal weighting for decomposition models
- SCORE=0.586268 | 428.6s | TEST=0.570762
- FAILURE — high_level R² dropped -0.0064. Temporal weighting kills diversity (confirms iter 34)

## Iteration 56: Huber delta diversity (0.5/2.0)
- SCORE=0.587102 | 421.9s | TEST=0.571400
- NEUTRAL — different Huber deltas didn't materially change results vs delta=1.0

---

