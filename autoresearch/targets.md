# SGE Target Reference

All targets describe the **next session's** outcome relative to the **current session's** geometry.
The runner explicitly excludes `next_*` and `target_*` columns from the feature set.

---

## 1. Core Regime Targets (Classification)

| Column | Type | Meaning |
|:---|:---|:---|
| `next_model` | String | 4-class outcome: UPSIDE, DOWNSIDE, INSIDE, OUTSIDE |
| `next_model_enc` | Int | Encoded: 0=UP, 1=DN, 2=IN, 3=OUT |

**Label logic** (defined in `m7_ranges.py`):
- **UPSIDE**: next DR_high > current DR_high, next DR_low >= current DR_low
- **DOWNSIDE**: next DR_low < current DR_low, next DR_high <= current DR_high
- **INSIDE**: next range stays within current range
- **OUTSIDE**: next session breaks BOTH current high AND low

**Class distribution** (full dataset):
- UPSIDE: 37.2%, DOWNSIDE: 31.7%, INSIDE: 20.9%, OUTSIDE: 10.2%

---

## 2. Magnitude Targets (Primary Regression)

Standardized to current session geometry for universal scaling.

| Column | Formula | Meaning |
|:---|:---|:---|
| `target_high_overflow` | (H_next - H_curr) / Range_curr | How far past current High the next session went |
| `target_low_overflow` | (L_curr - L_next) / Range_curr | How far past current Low the next session went |
| `target_range_expansion` | Range_next / Range_curr | Volatility multiplier for next session |
| `target_close_overflow` | (C_next - Mid_curr) / Range_curr | Where next session finished vs current mid |

**Notes:**
- Positive `target_high_overflow` = broke the high; negative = stayed below
- Positive `target_low_overflow` = broke the low; negative = stayed above
- `target_range_expansion` > 1.0 = wider session; < 1.0 = tighter
- 16 rows have DR range ≈ 0, producing extreme values (clip at ±10 recommended)

**Percentile ranges (p01–p99):**
- `target_high_overflow`: [-0.93, +2.54]
- `target_low_overflow`: [-0.96, +2.88]
- `target_range_expansion`: [0.27, 4.36]
- `target_close_overflow`: [-2.66, +2.48]

---

## 3. Percentage & Volatility Targets (Alternate Regression)

| Column | Meaning |
|:---|:---|
| `next_high_pct` | % change from current midpoint to next session high |
| `next_low_pct` | % change from current midpoint to next session low |
| `next_high_std` | Next high distance in standard deviations |
| `next_low_std` | Next low distance in standard deviations |
| `next_range_size` | Raw total points of next session's range |

---

## 4. Binary Break Targets (Thresholds)

| Column | Type | Meaning |
|:---|:---|:---|
| `target_next_breaks_cur_high` | Binary | 1 if next session High > current session High |
| `target_next_breaks_cur_low` | Binary | 1 if next session Low < current session Low |
| `target_sweep_pending_high` | Binary | 1 if high-probability sweep expected |
| `target_sweep_pending_low` | Binary | 1 if low-probability sweep expected |

**Base rates:**
- `target_next_breaks_cur_high`: 49.3%
- `target_next_breaks_cur_low`: 44.1%
- `target_sweep_pending_high`: 13.5%
- `target_sweep_pending_low`: 13.4%

---

## 5. Distributional Strength Targets (Phase 39)

| Column | Type | Meaning |
|:---|:---|:---|
| `target_high_strength` | 0–3 | Move intensity bucket (0=Weak, 3=Hyper-Expansion) |
| `target_low_strength` | 0–3 | Move intensity bucket (0=Weak, 3=Hyper-Expansion) |

**Derived in newer branches:**
- `e39_hi_bucket`, `e39_lo_bucket`: bucketed versions
- `e39_pair_bucket`: 16-state joint target (4 × high_bucket + low_bucket)

---

## 6. Meta Targets

| Column | Meaning |
|:---|:---|
| `next_hf` | Next session's High-Frequency energy score (binary) |
| `days_to_next_high_impact` | Calendar countdown to next major economic event |

---

## 7. Close-Anchored Targets (Output Layer)

Used for the coherent high/low layer (defined in `e18b_output_layer.py`):

| Column | Meaning |
|:---|:---|
| `target_close_pct` | % from current mid to next close |
| `target_pct_mode` | Copy of `next_high_pct` (fixed scaling) |
| `target_std_mode` | Copy of `next_high_std` (vol-adjusted scaling) |

---

## Feature Exclusion Rule

The runner **must** exclude these patterns from the feature set:
- All columns starting with `next_`
- All columns starting with `target_`
- The `model` and `model_vs_wddrb` label columns

This is enforced in `run_sge_fixed_period_split.py` and must be preserved in the autoresearch harness.
