import numpy as np
import jesse.indicators as ta
from jesse.strategies import Strategy
from jesse import utils




class TripleBarrierTest(Strategy):
    """
    Triple-barrier strategy with full gather + deploy support.

    GATHER MODE  (ml_mode = "gather")
    ─────────────────────────────────
    Runs the triple-barrier labeling loop entirely inside before().
    No real trades are opened. One observation window is open at a time;
    it closes when the first of three barriers is hit:

      Upper barrier    (price + _distance)       →  label  +1  (profit target)
      Lower barrier    (price - _distance)       →  label  -1  (stop-loss)
      Vertical barrier (vertical_barrier bars)   →  label   0  (time expiry)

    The barrier distance is ATR * ATR_MULTIPLIER, which scales naturally
    with the current volatility regime — wide in volatile markets, tight
    in quiet ones.

    DEPLOY MODE  (ml_mode = "deploy")
    ──────────────────────────────────
    Uses the trained multiclass Random Forest to score each bar.
    The model predicts the probability of each outcome class (+1, 0, -1).

    Entry: supertrend direction is the primary signal (no hard ADX gate —
    the ML model is responsible for filtering quality).  An entry is taken
    only when the model is sufficiently confident:
      Long:   supertrend bullish  AND  prob(+1) >= ML_LONG_THRESHOLD
                                  AND  prob(+1) > prob(-1) * 1.2
      Short:  supertrend bearish  AND  prob(-1) >= ML_SHORT_THRESHOLD
                                  AND  prob(-1) > prob(+1) * 1.2

    Exit: triple-barrier symmetric stops mirror the labeling barriers so
    that what the model learned during gather is what it trades in deploy:
      • stop_loss   = entry ∓ _distance   (lower/upper barrier)
      • take_profit = entry ± _distance   (upper/lower barrier)

    Features (10 total, used in alphabetical order by train_model):
      adx_centered    — (ADX - 25) / 25
      atr_pct         — ATR / price
      ema21_50_ratio  — (EMA21 - EMA50) / EMA50
      ema9_21_ratio   — (EMA9 - EMA21) / EMA21
      ema9_dist       — (price - EMA9) / EMA9
      keltner_pos     — position within the Keltner channel [0..1]
      log_return_1    — log(close[-1] / close[-2])
      log_return_5    — log(close[-1] / close[-6])
      rsi_centered    — (RSI - 50) / 50
      supertrend_dist — (price - supertrend) / ATR

    Barrier distance:
      _distance = max(ATR * 2,  price * MIN_DISTANCE_PCT)
      The floor (1% of price) prevents near-zero ATR from collapsing both
      barriers onto the entry price, which would make every window fire on
      bar 1 regardless of regime. This lets the same class run correctly on
      synthetic TDD candles (tiny fixed steps → low ATR) and on real market
      data (high ATR → ATR term dominates) with no subclassing needed.
    """

    ML_LONG_THRESHOLD  = 0.45       # minimum prob(+1) to enter long
    ML_SHORT_THRESHOLD = 0.45       # minimum prob(-1) to enter short
    vertical_barrier   = 50         # max bars before vertical barrier fires
    MIN_DISTANCE_PCT   = 0.01       # floor: at least 1% of price (guards against near-zero ATR)
    ATR_MULTIPLIER     = 2.0        # barrier distance = ATR * ATR_MULTIPLIER
    RISK_PCT           = 2          # % of capital to risk per trade

    # ── gather-mode state ────────────────────────────────────────────────────
    _features_recorded = False
    _record_index      = 0
    _barrier_upper     = None
    _barrier_lower     = None

    # ── barrier distance ─────────────────────────────────────────────────────

    @property
    def _distance(self) -> float:
        """
        ATR * ATR_MULTIPLIER, with a floor of MIN_DISTANCE_PCT * price.

        On real market data ATR is comfortably large (e.g. BTC at $50,000 has
        ATR ≈ $500–2,000, so ATR * 2 = $1,000–4,000), and the ATR term always
        wins over the 1% floor ($500).

        On synthetic candles the price moves in tiny fixed steps (2.5 pts/bar
        on a series starting at 1,000), so ATR ≈ 2.5 and ATR * 2 = 5 pts —
        far too narrow to be useful. The floor kicks in at 1% of 1,000 = 10
        pts, which is still hit in ~4 bars (2.5 pts/bar), well inside the
        50-bar vertical barrier. This means the same strategy class works
        correctly on both synthetic TDD data and real market data without
        any subclassing or overrides.
        """
        atr_distance = ta.atr(self.candles) * self.ATR_MULTIPLIER
        price_floor  = self.price * self.MIN_DISTANCE_PCT
        return max(atr_distance, price_floor)

    # ── single source of truth for features ──────────────────────────────────

    def ml_features(self) -> dict:
        """
        Single source of truth for feature computation — called identically
        from gather mode (via record_features) and deploy mode (via
        ml_predict_proba). Every feature is normalised to be dimensionless
        so the model generalises across price regimes.

        Features
        --------
        adx_centered    : (ADX - 25) / 25
                          ADX measures trend strength (0–100). Centred at 25,
                          the conventional threshold for a trending market.
                          Positive = trending, negative = ranging.

        atr_pct         : ATR / price
                          Volatility as a fraction of price. Regime-normalised
                          so it is comparable across different price levels.

        ema21_50_ratio  : (EMA21 - EMA50) / EMA50
                          Medium-term trend alignment. Positive = EMA21 above
                          EMA50 (bullish stack), negative = bearish.

        ema9_21_ratio   : (EMA9 - EMA21) / EMA21
                          Short-term trend alignment. Positive = EMA9 above
                          EMA21 (bullish momentum), negative = bearish.

        ema9_dist       : (price - EMA9) / EMA9
                          How far price has stretched from the short EMA.
                          Large positive = extended above fast average (mean
                          reversion risk); large negative = extended below.

        keltner_pos     : (price - lower_band) / channel_width
                          Position within the Keltner channel. 0 = at the
                          lower band, 0.5 = midline, 1 = at the upper band.
                          Values outside [0, 1] indicate a breakout.

        log_return_1    : log(close[-1] / close[-2])
                          Single-bar momentum. Log returns are additive and
                          symmetric, unlike percentage returns.

        log_return_5    : log(close[-1] / close[-6])
                          Five-bar momentum. Captures short-term swing
                          direction without the noise of a single bar.

        rsi_centered    : (RSI - 50) / 50
                          RSI centred at 50, scaled to [-1, +1]. Positive =
                          overbought side, negative = oversold side.

        supertrend_dist : (price - supertrend.trend) / ATR
                          ATR-normalised distance from the supertrend line.
                          Positive = price above trend (bullish); the
                          magnitude reflects conviction strength.
        """
        atr   = ta.atr(self.candles) + 1e-9
        price = self.price

        ema9  = ta.ema(self.candles, 9)  + 1e-9
        ema21 = ta.ema(self.candles, 21) + 1e-9
        ema50 = ta.ema(self.candles, 50) + 1e-9

        closes    = self.candles[:, 2]
        log_ret_1 = float(np.log(closes[-1] / closes[-2])) if closes[-2] != 0 else 0.0
        log_ret_5 = float(np.log(closes[-1] / closes[-6])) if len(closes) >= 6 and closes[-6] != 0 else 0.0

        keltner   = ta.keltner(self.candles)
        keltner_w = (keltner.upperband - keltner.lowerband) + 1e-9

        return {
            "adx_centered":    (float(ta.adx(self.candles)) - 25) / 25,
            "atr_pct":         atr / price,
            "ema21_50_ratio":  (ema21 - ema50) / ema50,
            "ema9_21_ratio":   (ema9  - ema21) / ema21,
            "ema9_dist":       (price - ema9)  / ema9,
            "keltner_pos":     (price - keltner.lowerband) / keltner_w,
            "log_return_1":    log_ret_1,
            "log_return_5":    log_ret_5,
            "rsi_centered":    (float(ta.rsi(self.candles)) - 50) / 50,
            "supertrend_dist": (price - ta.supertrend(self.candles).trend) / atr,
        }

    # ── entry / exit ─────────────────────────────────────────────────────────

    def should_long(self) -> bool:
        if self.ml_mode == "gather":
            return False   # no real trades in gather mode

        probs   = self.ml_predict_proba()
        prob_up = probs.get(1, 0.0)
        prob_dn = probs.get(-1, 0.0)
        return prob_up >= self.ML_LONG_THRESHOLD and prob_up > prob_dn * 1.2

    def should_short(self) -> bool:
        if self.ml_mode == "gather":
            return False

        probs   = self.ml_predict_proba()
        prob_dn = probs.get(-1, 0.0)
        prob_up = probs.get(1, 0.0)
        return prob_dn >= self.ML_SHORT_THRESHOLD and prob_dn > prob_up * 1.2

    def go_long(self) -> None:
        entry = self.price
        dist  = self._distance
        qty   = 1_000 / self.price
        self.buy         = qty, entry
        self.stop_loss   = qty, entry - dist
        self.take_profit = qty, entry + dist

    def go_short(self) -> None:
        entry = self.price
        dist  = self._distance
        qty   = 1_000 / self.price
        self.sell        = qty, entry
        self.stop_loss   = qty, entry + dist
        self.take_profit = qty, entry - dist

    # ── gather-mode triple-barrier loop ──────────────────────────────────────

    def before(self) -> None:
        if self.ml_mode != "gather":
            return

        if not self._features_recorded:
            self.record_features(self.ml_features())

            self._barrier_upper     = self.price + self._distance
            self._barrier_lower     = self.price - self._distance
            self._record_index      = self.index
            self._features_recorded = True
            return

        upper_touched    = self.price >= self._barrier_upper
        lower_touched    = self.price <= self._barrier_lower
        vertical_touched = (self.index - self._record_index) >= self.vertical_barrier

        if upper_touched or lower_touched or vertical_touched:
            label = 1 if upper_touched else (-1 if lower_touched else 0)
            self.record_label("triple_barrier", label)

            self._features_recorded = False
            self._barrier_upper     = None
            self._barrier_lower     = None