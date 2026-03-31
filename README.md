# Triple-Barrier ML Strategy

Source code for the **Triple-Barrier Machine Learning** YouTube video by [Jesse](https://jesse.trade).

This repository contains a complete end-to-end example of how to build, train, and deploy a machine-learning-powered trading strategy using Jesse's built-in ML pipeline, verified against deterministic synthetic data before touching real market data.

---

## What is the Triple-Barrier Method?

The triple-barrier method is a labeling technique for financial time series introduced by Marcos Lopez de Prado in *Advances in Financial Machine Learning*. Instead of labeling a bar based on a fixed future horizon, it labels each observation based on which of three barriers is hit first:

| Barrier | Condition | Label |
|---|---|---|
| Upper barrier | Price rises by  |  (profit target) |
| Lower barrier | Price falls by  |  (stop-loss) |
| Vertical barrier |  bars elapse |  (time expiry) |

The barrier distance is , which scales naturally with volatility.

---

## Repository Structure



###  - the TDD script

Generates 6 months of synthetic 1-minute candles across 16 deterministic price regimes (4 repetitions of up - sideways - down - sideways) and runs the full pipeline in three phases:

- **Phase 1 - Gather:** Runs the strategy in  mode to collect triple-barrier-labeled feature samples.
- **Phase 2 - Train:** Trains a Random Forest classifier and saves model artefacts to .
- **Phase 3 - Deploy:** Runs a full backtest in  mode using the saved model to confirm the pipeline produces actual trades.

###  - the strategy

A Jesse strategy class that operates in two modes via the  class variable:

- **** - runs the triple-barrier labeling loop in , records features and labels, opens no real trades.
- **** - loads the trained model and enters trades based on ML confidence thresholds, with stop-loss and take-profit mirroring the labeling barriers.

**10 features (all dimensionless):**

| Feature | Description |
|---|---|
|  |  - trend strength, centred at the trending threshold |
|  |  - volatility as a fraction of price |
|  |  - medium-term trend alignment |
|  |  - short-term trend alignment |
|  |  - stretch from the fast EMA |
|  | Position within the Keltner channel [0..1] |
|  |  - single-bar momentum |
|  |  - five-bar momentum |
|  |  - RSI scaled to [-1, +1] |
|  |  - ATR-normalised distance from the trend line |

---

## Requirements

- [Jesse](https://docs.jesse.trade) (latest)
- 

---

## Usage

Place the  folder inside your Jesse project's  directory, then run the TDD script from your Jesse project root:

================================================================
  Triple-Barrier TDD  ·  Synthetic 6-Month / 16-Regime Series
================================================================

─── Generating synthetic price series ──────────────────────────

  Total bars        : 259,200
  Bars per regime   : 16,200  (~11.2 days)
  Price range       : 990.00 – 41510.00

  #     Regime             Start         End
  ────  ────────────  ──────────  ──────────
  1     uptrend          1002.50    41500.00
  2     sideways        41500.00    41498.95
  3     downtrend       41497.50     1000.00
  4     sideways         1000.00      998.95
  5     uptrend          1002.50    41500.00
  6     sideways        41500.00    41498.95
  7     downtrend       41497.50     1000.00
  8     sideways         1000.00      998.95
  9     uptrend          1002.50    41500.00
  10    sideways        41500.00    41498.95
  11    downtrend       41497.50     1000.00
  12    sideways         1000.00      998.95
  13    uptrend          1002.50    41500.00
  14    sideways        41500.00    41498.95
  15    downtrend       41497.50     1000.00
  16    sideways         1000.00      998.95

─── PHASE 1 — Gather ML data ───────────────────────────────────

  Candles  : 259,200  (3150 1m bars used as warm-up  →  210 15m candles)
  Regimes  : 16  (4× up → sideways → down → sideways)
  Strategy : TripleBarrierTest  (distance = max(ATR*2, price*1%), vertical_barrier=50)
  Features : 10 production indicators


════════════════════════════════════════════════════════════════
            ML DATA COLLECTION  ·  TripleBarrierTest
════════════════════════════════════════════════════════════════

─── BACKTEST RESULTS ───────────────────────────────────────────

  No trades were opened during the backtest.
  The ML gather mode runs on entry signals, not closed trades.

─── DATASET COLLECTED ──────────────────────────────────────────

  Data points                   1,584
  triple_barrier = -1             740  (46.7%)
  triple_barrier = 1              676  (42.7%)
  triple_barrier = 0              168  (10.6%)
  Features per sample              10
  Date range                   2021-01-03 → 2021-06-29

────────────────────────────────────────────────────────────────

════════════════════════════════════════════════════════════════
       MODEL TRAINING  ·  TripleBarrierTest  [MULTICLASS]
════════════════════════════════════════════════════════════════

─── DATASET ────────────────────────────────────────────────────

  Samples                       1,584  (10 features)
  Train set                     1,267  2021-01-03 → 2021-05-19
  Test set                        317  2021-05-19 → 2021-06-29
  triple_barrier = -1             740  (46.7%)
  triple_barrier = 1              676  (42.7%)
  triple_barrier = 0              168  (10.6%)

─── FEATURE IMPORTANCE ─────────────────────────────────────────

  Rank  Feature                   RFE   F-val  |Corr|  CV-Impact   Score
  ──── ──────────────────────── ────  ──────  ──────  ─────────  ──────
  1     keltner_pos                 1  53851.79   0.994    +0.0028    1.50
  2     rsi_centered                2  49944.59   0.994    +0.0028    2.25
  3     ema21_50_ratio              7  770.66   0.740    +0.0028    4.75
  4     supertrend_dist             8  8497.63   0.965    +0.0019    4.75
  5     atr_pct                     4    2.26   0.038    +0.0199    6.00
  6     log_return_1                3  408.60   0.627    +0.0009    6.50
  7     adx_centered                5  2559.56   0.035    -0.0047    7.25
  8     ema9_21_ratio              10  585.42   0.693    -0.0009    7.25
  9     log_return_5                6  468.04   0.652    -0.0009    7.25
  10    ema9_dist                   9  502.37   0.665    -0.0009    7.50

  Column guide:
  ┌─────────────┬──────────────────────────────────────────────────────────┐
  │ RFE         │ Recursive Feature Elimination rank (proxy estimator).    │
  │             │ 1 = most important. Lower is better.                     │
  │ F-val       │ ANOVA F-statistic (classification).                      │
  │             │ Higher = more discriminative.                            │
  │ |Corr|      │ Absolute Pearson correlation with the label.             │
  │             │ Higher = stronger linear relationship.                   │
  │ CV-Impact   │ Baseline CV metric minus CV metric without this feature. │
  │             │ Positive = feature helps (classification: higher acc).     │
  │ Score       │ Consensus rank (lower = more consistently important).    │
  └─────────────┴──────────────────────────────────────────────────────────┘

─── FIT ────────────────────────────────────────────────────────

  Fitting RandomForestClassifier on 1,267 samples …

─── MODEL PERFORMANCE ──────────────────────────────────────────

  Accuracy   99.7%     ROC AUC (macro OVR)  1.000     MCC  +0.994

                        Pred  -1  Pred   0  Pred   1
  Actual  -1  (triple_barrier)       184         1         0
  Actual   0  (triple_barrier)         0        42         0
  Actual   1  (triple_barrier)         0         0        90

  Class           Precision  Recall      F1  Support
  ──────────────  ─────────  ──────  ──────  ───────
  -1                  1.000   0.995   0.997      185
  0                   0.977   1.000   0.988       42
  1                   1.000   1.000   1.000       90

─── FEATURE IMPACT  (retrain without each feature, test set accuracy) 

  Baseline accuracy: 99.68%

  Feature                     Accuracy    Change  Verdict
  ────────────────────────  ──────────  ────────  ──────────────────────
  adx_centered                   99.7%    +0.0%    neutral
  atr_pct                        99.7%    +0.0%    neutral
  ema21_50_ratio                 99.7%    +0.0%    neutral
  ema9_21_ratio                  99.7%    +0.0%    neutral
  ema9_dist                      99.7%    +0.0%    neutral
  keltner_pos                    99.7%    +0.0%    neutral
  log_return_1                   99.7%    +0.0%    neutral
  log_return_5                   99.7%    +0.0%    neutral
  rsi_centered                   99.7%    +0.0%    neutral
  supertrend_dist                99.7%    +0.0%    neutral

────────────────────────────────────────────────────────────────
  Model    →  strategies/TripleBarrierTest/model.pkl
  Scaler   →  strategies/TripleBarrierTest/scaler.pkl
────────────────────────────────────────────────────────────────

─── Model quality check ────────────────────────────────────────

  Metric                               Value   Threshold    Status
  ──────────────────────────────  ──────────  ──────────  ────────
  Accuracy                             99.7%       60.0%    PASS ✓
  MCC                                  0.994       0.400    PASS ✓

  Model quality is well above random chance on synthetic data.
  The triple-barrier labeling and training pipeline are correct.

─── PHASE 3 — Deploy backtest  (ml_mode = 'deploy'  on synthetic data) 

  Running backtest …  (256,050 trading bars)


─── Deploy backtest results ────────────────────────────────────

  Metric                                 Value
  ──────────────────────────────  ────────────
  Total trades                            1816
  Win rate                               99.83
  Net profit %                         251.04%
  Sharpe ratio                           10.80

  Deploy pipeline produced 1816 trade(s) on synthetic data. ✓
================================================================

  RESULT: ALL CHECKS PASSED ✓

  The gather → train → deploy pipeline is verified on synthetic data.
  Next step: retrain on real historical candles and backtest OOS.

This will:
1. Generate synthetic candles and collect labeled samples (gather phase).
2. Train a Random Forest and save , , and  into .
3. Run a deploy-mode backtest to confirm the pipeline produces trades.

Once you have verified the pipeline on synthetic data, swap out the synthetic candles for real ones and adapt the strategy to your own setup.

---

## License

MIT
