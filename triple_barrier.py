"""
Triple-Barrier TDD Script
=========================
Generates 6 months of synthetic 1-minute candles (259,200 bars) across
16 deterministic price regimes — 4 repetitions of the cycle:

    up → sideways → down → sideways

    Each regime is 259,200 / 16 = 16,200 bars (~11.25 days).

PHASE 1 — gather
    Runs TripleBarrierTest in gather mode against the synthetic candles
    and collects labelled feature samples via the triple-barrier loop.

PHASE 2 — train
    Trains a Random Forest on those samples and saves the model artefacts
    to strategies/TripleBarrierTest/ so that ml_predict_proba() finds
    them when the strategy runs in deploy mode.

PHASE 3 — deploy backtest
    Switches TripleBarrierTest to ml_mode = "deploy" and runs a full
    backtest against the same synthetic candles using jesse.research.backtest().
    This confirms the end-to-end pipeline: gather → train → deploy all work
    on the same data, and that the model produces actual trades.

Why 16 regimes instead of 6?
    train_model() performs a strict chronological split: it sorts all
    samples by their "time" field and reserves the last 20% as the test
    set.  With only 6 long regimes the final 20% of bars fell entirely
    inside a single regime (all one label class), making the test set
    class-degenerate and MCC undefined.

    With 16 short regimes the 4-regime cycle (up/sideways/down/sideways)
    repeats four times, so the last 20% of bars spans roughly one full
    cycle and naturally contains all three label classes (+1 / 0 / -1) in
    both the train and test splits — no timestamp shuffling required.

If the implementation is correct the model should achieve near-perfect
accuracy and MCC on this clean synthetic data, proving the labeling and
training pipeline are correct before touching real market data.

Usage:
    cd /path/to/bot
    python triple_barrier.py
"""

import math
import sys

from sklearn.ensemble import RandomForestClassifier

import jesse.helpers as jh
from jesse.research import backtest, candles_from_close_prices, gather_ml_data, train_model
from strategies.TripleBarrierTest import TripleBarrierTest


# ─── Constants ────────────────────────────────────────────────────────────────

NUM_REGIMES        = 16
TOTAL_CANDLES      = 6 * 30 * 24 * 60        # 259,200 — 6 months of 1-minute bars
CANDLES_PER_REGIME = TOTAL_CANDLES // NUM_REGIMES  # 16,200 bars per regime (~11.25 days)

EXCHANGE  = "Test Exchange"
SYMBOL    = "TEST-USDT"
TIMEFRAME = "15m"

# WARMUP is expressed in 1m bars (the unit candles_from_close_prices produces).
# The strategy runs on TIMEFRAME candles, so to get 210 fully-formed 15m candles
# for indicator warm-up (enough for EMA50, supertrend, ADX to converge) we need
# 210 × 15 = 3,150 underlying 1m bars.
_TF_MINUTES = int(TIMEFRAME[:-1]) if TIMEFRAME.endswith("m") else int(TIMEFRAME[:-1]) * 60
WARMUP      = 210 * _TF_MINUTES   # 1m bars  →  210 candles at the trading timeframe

W = 64   # print width

# The 16-regime cycle: 4 repetitions of up → sideways → down → sideways.
# Each entry is (label, direction) where direction is +1 (up), 0 (sideways),
# or -1 (down) and is used by _generate_close_prices() to build that segment.
_REGIME_CYCLE = (
    ("uptrend",   +1),
    ("sideways",   0),
    ("downtrend", -1),
    ("sideways",   0),
) * 4   # 16 entries total


# ─── Synthetic price series ───────────────────────────────────────────────────

def _generate_close_prices() -> list:
    """
    Build a fully deterministic close-price series split across 16 regimes
    (4 repetitions of up → sideways → down → sideways).

    A fixed absolute step of 2.5 pts/bar is used (instead of a percentage
    move) so the price cannot compound exponentially over long windows.
    Starting price is 1,000. The strategy's 1 % ATR floor = 10 pts, which
    is reached in 10 / 2.5 = 4 bars — well inside the 50-bar vertical
    barrier, so the labeling loop always produces meaningful labels on this
    synthetic data.

    Using 16 short regimes means the chronological 80/20 train/test split
    covers approximately one full cycle in the test slice, guaranteeing
    that all three label classes appear in both halves without any need to
    shuffle or manipulate timestamps.
    """
    prices = []
    price  = 1000.0

    for label, direction in _REGIME_CYCLE:
        if direction == +1:
            # Uptrend: price rises 2.5 pts every bar
            for _ in range(CANDLES_PER_REGIME):
                price = round(price + 2.5, 4)
                prices.append(price)

        elif direction == -1:
            # Downtrend: price falls 2.5 pts every bar
            for _ in range(CANDLES_PER_REGIME):
                price = round(price - 2.5, 4)
                prices.append(price)

        else:
            # Sideways: price oscillates ±10 pts around the current level
            base = price
            for i in range(CANDLES_PER_REGIME):
                prices.append(round(base + 10.0 * math.sin(2 * math.pi * i / 60), 4))
            # price stays at 'base' after the sideways segment (sin ends near 0)

    return prices


# ─── Print helpers ────────────────────────────────────────────────────────────

def _header(title: str) -> None:
    print("=" * W)
    print(" " * ((W - len(title)) // 2) + title)
    print("=" * W)

def _section(title: str) -> None:
    print(f"\n─── {title} {'─' * max(0, W - len(title) - 5)}")

def _footer() -> None:
    print("=" * W)


# ─── Phase 1 — gather ────────────────────────────────────────────────────────

def phase_gather(close_prices: list) -> list:
    """Run gather_ml_data() against the synthetic candles and return data points."""
    _section("PHASE 1 — Gather ML data")

    print(f"\n  Candles  : {len(close_prices):,}  ({WARMUP} 1m bars used as warm-up  →  {WARMUP // _TF_MINUTES} {TIMEFRAME} candles)")
    print(f"  Regimes  : {NUM_REGIMES}  (4× up → sideways → down → sideways)")
    print(f"  Strategy : TripleBarrierTest  (distance = max(ATR*2, price*1%), vertical_barrier=50)")
    print(f"  Features : 10 production indicators\n")

    # Build ONE continuous candle array from all close prices so that the
    # warm-up and trading slices share a single contiguous timestamp sequence.
    # Splitting into two separate candles_from_close_prices() calls would make
    # both arrays start at the same hardcoded timestamp, breaking Jesse's
    # internal warm-up candle lookup.
    all_candles = candles_from_close_prices(close_prices)

    candle_dict = lambda arr: {
        jh.key(EXCHANGE, SYMBOL): {"exchange": EXCHANGE, "symbol": SYMBOL, "candles": arr}
    }

    result = gather_ml_data(
        config = {
            "starting_balance":      10_000,
            "fee":                   0.0,
            "type":                  "futures",
            "futures_leverage":      1,
            "futures_leverage_mode": "cross",
            "exchange":              EXCHANGE,
            "warm_up_candles":       WARMUP,
        },
        routes = [{"exchange": EXCHANGE, "strategy": "TripleBarrierTest",
                   "symbol": SYMBOL, "timeframe": TIMEFRAME}],
        data_routes    = [],
        candles        = candle_dict(all_candles[WARMUP:]),   # trading bars
        warmup_candles = candle_dict(all_candles[:WARMUP]),   # warm-up bars
        csv_path       = None,   # no CSV export for this TDD run
        verbose        = True,
    )

    data_points = result["data_points"]
    if not data_points:
        print("\n  ERROR: No data points collected. Check the strategy.")
        sys.exit(1)

    return data_points


# ─── Phase 2 — train ─────────────────────────────────────────────────────────

def phase_train(data_points: list) -> dict:
    """Train a Random Forest and save artefacts to strategies/TripleBarrierTest/.

    No timestamp shuffling is needed here.  Because the synthetic series
    uses 16 short regimes (4 full up/sideways/down/sideways cycles), the
    chronological last-20% test slice spans roughly one full cycle and
    naturally contains all three label classes (+1, 0, -1).  train_model()
    can therefore perform a clean chronological split and compute MCC
    without any manipulation of the "time" fields.
    """
    return train_model(
        data      = data_points,
        estimator = RandomForestClassifier(
            n_estimators = 300,
            max_depth    = 8,
            class_weight = "balanced",   # handles any residual class imbalance
            random_state = 42,
        ),
        task       = "multiclass",
        test_ratio = 0.2,
        save_to    = "strategies/TripleBarrierTest",
        verbose    = True,
        name       = "TripleBarrierTest",
    )


# ─── Phase 3 — deploy backtest ───────────────────────────────────────────────

def phase_deploy(close_prices: list) -> dict:
    """Run a deploy-mode backtest on the same synthetic candles.

    We temporarily patch TripleBarrierTest.ml_mode to "deploy" so the
    strategy uses the model artefacts saved by phase_train().  The class
    variable is restored to "gather" afterwards so the module stays in a
    clean state if anything else imports it.

    The same candle split used in phase_gather() is reused here — warm-up
    bars feed the indicator warm-up and the trading slice is what the
    backtest engine actually simulates.
    """
    _section("PHASE 3 — Deploy backtest  (ml_mode = 'deploy'  on synthetic data)")

    # Patch the class-level ml_mode so the strategy uses the saved model.
    # We pass the class object directly (not a string name) in the routes so
    # that Jesse uses this patched version without touching the file on disk.
    TripleBarrierTest.ml_mode = "deploy"

    try:
        all_candles = candles_from_close_prices(close_prices)

        candle_dict = lambda arr: {
            jh.key(EXCHANGE, SYMBOL): {"exchange": EXCHANGE, "symbol": SYMBOL, "candles": arr}
        }

        print(f"\n  Running backtest …  ({len(close_prices) - WARMUP:,} trading bars)\n")

        result = backtest(
            config = {
                "starting_balance":      10_000,
                "fee":                   0.0,
                "type":                  "futures",
                "futures_leverage":      1,
                "futures_leverage_mode": "cross",
                "exchange":              EXCHANGE,
                "warm_up_candles":       WARMUP,
            },
            routes = [{"exchange": EXCHANGE, "strategy": TripleBarrierTest,
                           "symbol": SYMBOL, "timeframe": TIMEFRAME}],
            data_routes    = [],
            candles        = candle_dict(all_candles[WARMUP:]),
            warmup_candles = candle_dict(all_candles[:WARMUP]),
            generate_logs  = False,
        )
    finally:
        # Always restore the class variable so the module is reusable.
        TripleBarrierTest.ml_mode = "gather"

    return result


def print_deploy_results(result: dict) -> bool:
    """Print a formatted summary of the deploy backtest and return True if it passes.

    The minimum bar: the model must have opened at least one trade.
    A strategy that never enters is not useful regardless of reported metrics.
    """
    _section("Deploy backtest results")

    metrics = result.get("metrics", {})
    total   = metrics.get("total", 0)

    rows = [
        ("Total trades",          total,                                          None),
        ("Win rate",               metrics.get("win_rate", 0.0) * 100,                 None),
        ("Net profit %",           f'{round(metrics.get("net_profit_percentage", 0.0), 2)}%',    None),
        ("Sharpe ratio",           metrics.get("sharpe_ratio", 0.0),             None),
    ]

    print()
    print(f"  {'Metric':<30}  {'Value':>12}")
    print(f"  {'─'*30}  {'─'*12}")
    for label, value, _ in rows:
        if isinstance(value, float):
            fmt = f"{value:.2f}"
        else:
            fmt = str(value)
        print(f"  {label:<30}  {fmt:>12}")

    # Gate: at least one trade must have been opened.
    passed = total >= 1
    print()
    if passed:
        print(f"  Deploy pipeline produced {total} trade(s) on synthetic data. ✓")
    else:
        print("  FAIL ✗  —  no trades were opened. Check ML thresholds or strategy logic.")

    return passed


# ─── Phase 2 validation ──────────────────────────────────────────────────────

def validate_model(train_result: dict) -> bool:
    """
    Verify the model is well above random chance on the synthetic data.
    Thresholds: accuracy >= 60%, MCC >= 0.40.
    Random chance for 3 balanced classes is 33%, so these are non-trivial.
    """
    _section("Model quality check")

    metrics  = train_result.get("metrics", {})
    accuracy = metrics.get("accuracy", 0.0)
    mcc      = metrics.get("mcc", 0.0)
    checks   = [("Accuracy", accuracy, 0.60), ("MCC", mcc, 0.40)]

    print()
    print(f"  {'Metric':<30}  {'Value':>10}  {'Threshold':>10}  {'Status':>8}")
    print(f"  {'─'*30}  {'─'*10}  {'─'*10}  {'─'*8}")
    for label, value, threshold in checks:
        ok  = value >= threshold
        fmt = f"{value:.1%}"    if label == "Accuracy" else f"{value:.3f}"
        thr = f"{threshold:.1%}" if label == "Accuracy" else f"{threshold:.3f}"
        print(f"  {label:<30}  {fmt:>10}  {thr:>10}  {'PASS ✓' if ok else 'FAIL ✗':>8}")

    passed = all(v >= t for _, v, t in checks)
    print()
    if passed:
        print("  Model quality is well above random chance on synthetic data.")
        print("  The triple-barrier labeling and training pipeline are correct.")
    else:
        print("  Model quality is too low — this indicates a bug in the pipeline.")

    return passed


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _header("Triple-Barrier TDD  ·  Synthetic 6-Month / 16-Regime Series")

    _section("Generating synthetic price series")
    close_prices = _generate_close_prices()
    print(f"\n  Total bars        : {len(close_prices):,}")
    print(f"  Bars per regime   : {CANDLES_PER_REGIME:,}  (~{CANDLES_PER_REGIME / 1440:.1f} days)")
    print(f"  Price range       : {min(close_prices):.2f} – {max(close_prices):.2f}")
    print()
    print(f"  {'#':<4}  {'Regime':<12}  {'Start':>10}  {'End':>10}")
    print(f"  {'─'*4}  {'─'*12}  {'─'*10}  {'─'*10}")
    for i, (lbl, _) in enumerate(_REGIME_CYCLE):
        s = close_prices[i * CANDLES_PER_REGIME]
        e = close_prices[min((i + 1) * CANDLES_PER_REGIME - 1, len(close_prices) - 1)]
        print(f"  {i+1:<4}  {lbl:<12}  {s:>10.2f}  {e:>10.2f}")

    data_points    = phase_gather(close_prices)
    train_result   = phase_train(data_points)
    model_passed   = validate_model(train_result)

    deploy_result  = phase_deploy(close_prices)
    deploy_passed  = print_deploy_results(deploy_result)

    passed = model_passed and deploy_passed

    _footer()
    print()
    if passed:
        print("  RESULT: ALL CHECKS PASSED ✓")
        print()
        print("  The gather → train → deploy pipeline is verified on synthetic data.")
        print("  Next step: retrain on real historical candles and backtest OOS.")
        print()
        sys.exit(0)
    else:
        print("  RESULT: SOME CHECKS FAILED ✗  — fix the pipeline before using real data.")
        print()
        sys.exit(1)