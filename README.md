# SGE AutoResearch

An LLM-driven research loop for next-session range geometry on ES futures, run under a frozen charter. The agent edits one file (`autoresearch/train.py`); everything else — date splits, metrics, targets, features — is off-limits. Each iteration is a single architectural hypothesis logged with score and decision.

48 iterations. Baseline composite 0.5806 → best 0.5876. Top-1 accuracy 63.7% on the 2023–2026 holdout.

## What it predicts

Six coupled targets for the *next* intraday session:

| # | Target | Type | |
|---|---|---|---|
| 1 | `high_level` | regression | std-normalized next-range high |
| 2 | `low_level` | regression | std-normalized next-range low |
| 3 | `range_size` | regression | next-range magnitude |
| 4 | `break_high` | binary | next high exceeds current high? |
| 5 | `break_low` | binary | next low falls below current low? |
| 6 | `regime` | 4-class | UPSIDE / DOWNSIDE / INSIDE / OUTSIDE |

`high_level - low_level ≈ range_size`. `regime` is a categorical summary of the break/level structure. Architectures that ignore this coupling leave signal on the table — and iterations that exploited it dominated the gains.

## Why "AutoResearch"

Most ML research is humans editing models and writing up what worked. This repo flips that: the charter (`autoresearch/program.md`) pins everything except the architecture. Features, splits, hyperparameters, and metrics are all locked. The agent proposes architectural mechanisms — stacking, ensemble math, target coupling, loss-function design — and the fixed evaluator either accepts the result or doesn't. Anti-thrashing rules prevent flailing on the same idea.

```
autoresearch/run_experiment.sh
  ├── train.py        ← only editable file
  ├── evaluate.py     ← frozen scorer
  └── walkforward.py  ← frozen 10-year quarterly CV
```

`experiments/research_log.md` is the artifact. Every hypothesis, every result, including the failures. No curated highlight reel.

## Headline result

Iteration 37 won. The stack:

- **Regime**: CatBoost classifier with temporal sample weighting (recent data weighted up)
- **Break high / break low**: 3-depth ensemble (depths 3, 6, 10) with val-optimized F1 weights per side
- **Range size**: depth-3 RMSE + depth-6 Huber for loss diversity
- **High level / low level**: OLS joint optimization across two prediction routes — decomposition (`mid + half_range`) and direct prediction — with negative weights allowed for error decorrelation

| Metric | Val | Test (2023–2026) |
|---|---|---|
| Composite score | **0.5876** | 0.5732 |
| Regime macro F1 | 0.5715 | — |
| Top-1 accuracy (regime) | — | **63.7%** |
| Top-2 accuracy (regime) | — | 86.4% |
| At P > 0.60 | — | >72% |

Five iterations did most of the work:

| Iter | Mechanism | Δ composite |
|---|---|---|
| 21 | Val-optimized ensemble weights | +0.0020 |
| 25 | Temporal weighting (regime) | +0.0030 |
| 30 | Val-optimized binary F1 weights | +0.0017 |
| 32 | Huber-loss diversity (range_size) | +0.0004 |
| 37 | OLS joint optimization (high/low) | +0.0005 |

Iteration 39 then halved training time (25 → 9.8 min) for −0.001 composite. Production picked the speed variant.

## Layout

```
autoresearch/
  program.md       frozen charter — read this first
  targets.md       6-target spec + coupling
  train.py         editable surface; all architectural choices live here
  evaluate.py      composite scoring (val/test)
  walkforward.py   quarterly walk-forward (2016–2025)
  search.py        grid-search utility for ensemble weights
  run_experiment.sh
  experiment_break_stacking.py   worked example

config/experiment.yaml             model hyperparameters
experiments/research_log.md        iteration log (hypothesis/result/decision)
experiments/best_config.yaml       Iter 37 config
experiments/best_score.txt         0.587581
elite_100_refined.txt              98-feature whitelist

dashboard/agentsmith_web.py        live signal viewer (TradingView Lightweight Charts)
```

## Dashboard

`dashboard/agentsmith_web.py` is the live signal viewer — a single Python file that runs a local HTTP server and renders 5-min ES candles plus next-session predictions in a TradingView Lightweight Charts UI. It's a snapshot from the production trading stack: data feed (tastytrade OAuth), live prediction engine, and HTML/JS rendering all in one file.

It won't run standalone — it expects a tastytrade OAuth session (`TASTYTRADE_PROVIDER_SECRET`, `TASTYTRADE_REFRESH_TOKEN` env vars), a `live_tastytrade_terminal` module, and the trained CatBoost models on disk. Included here as a code reference, not a runnable demo.

## Reproducing

You need `data/m7_ranges_ES_all_features.parquet` — ES 5-min bars with the 559-column session-geometry manifold (gap features, TPO migration, institutional entropy flux, phase-space orbit, percentile-rank ML features). The feature build pipeline isn't here. This repo is about the research methodology, not the manifold.

```
pip install catboost numpy pandas pyyaml scikit-learn scipy
bash autoresearch/run_experiment.sh
```

Splits are frozen: train ≤ 2019, val 2020–2022, test ≥ 2023.

The agent that ran the iterations operated remotely over SSH against a workstation with the data, with `run_experiment.sh` as its single available action. The charter and the wrapper script are the entire control surface.

## Why a frozen charter

The hardest problem with iterative ML research is scope creep. If each experiment can also tweak features, hyperparameters, splits, and metrics, you can't tell whether the "improvement" is architecture or lucky tuning. The charter constrains the editable surface to architectural mechanisms — stacking, coupling, ensemble math — so every result is attributable to its hypothesis. Bad ideas die fast and the research log stops being a curated success story.

## License

MIT.
