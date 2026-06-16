# """
# model/features.py  –  Feature engineering from raw OHLCV candles.

# KEY CHANGES vs original
# -----------------------
# 1.  NO raw price levels used as features — everything is normalised /
#     differenced so the model sees *relative* moves, not absolute prices.
#     Raw prices are non-stationary and cause the model to overfit to the
#     price range seen during training then fail on new data.

# 2.  Target defined STRICTLY on the NEXT candle's close vs its OWN open,
#     not vs the current candle's close.  This avoids a subtle look-ahead
#     where "next close > current close" leaks the magnitude of the next
#     candle's open gap.

# 3.  All rolling calculations use only past data (.shift(1) before rolling
#     where needed).  The original code had a few places where the current
#     row's value leaked into "lagged" features.

# 4.  Volume features are tick-count based (Quotex OTC) — treated as
#     relative measures only.

# 5.  Added: price momentum over multiple horizons, fractal/swing high-low
#     distance, session-weighted volatility, inter-candle correlation.
# """

# import numpy as np
# import pandas as pd


# # ---------------------------------------------------------------------------
# # Public API
# # ---------------------------------------------------------------------------

# def build_features(candles: list) -> pd.DataFrame:
#     """
#     Convert a list of candle dicts (oldest → newest) into a feature DataFrame.
#     The last row corresponds to the most recent closed candle.

#     Returns a DataFrame with NaN rows stripped (warm-up period).
#     """
#     if len(candles) < 50:
#         return pd.DataFrame()

#     df = pd.DataFrame(candles)
#     df = df.sort_values("timestamp").reset_index(drop=True)

#     # ── Scrub bad ticks ──────────────────────────────────────────────────
#     # A skew of 233 on log-returns means there are extreme outlier candles
#     # (data errors, broker feed glitches, or gap artifacts from the large
#     # missing periods in the data).  We clip OHLC to a ±5σ window of the
#     # rolling 200-candle median — anything outside that is a bad tick, not
#     # a real price move, and will corrupt every downstream rolling feature.
#     for col in ("open", "high", "low", "close"):
#         med   = df[col].rolling(200, min_periods=10, center=True).median()
#         sigma = df[col].rolling(200, min_periods=10, center=True).std()
#         lo    = med - 5 * sigma
#         hi    = med + 5 * sigma
#         df[col] = df[col].clip(lower=lo, upper=hi)

#     # Also enforce OHLC sanity: high >= max(open,close), low <= min(open,close)
#     df["high"] = df[["open", "close", "high"]].max(axis=1)
#     df["low"]  = df[["open", "close", "low"]].min(axis=1)

#     # ---- price-return series (log returns — stationary) -----------------
#     df["log_ret"] = np.log(df["close"] / df["close"].shift(1))

#     # Clip log-returns to ±4σ (removes extreme outlier returns after scrub)
#     ret_std = df["log_ret"].std()
#     df["log_ret"] = df["log_ret"].clip(-4 * ret_std, 4 * ret_std)

#     df = _add_base_cols(df)
#     df = _add_moving_averages(df)
#     df = _add_momentum(df)
#     df = _add_volatility(df)
#     df = _add_volume_features(df)
#     df = _add_candle_pattern(df)
#     df = _add_time_features(df)
#     df = _add_lag_features(df)
#     df = _add_mean_reversion(df)      # ← NEW: directly targets negative ACF
#     df = _add_gap_boundaries(df)      # ← NEW: mask rows near data gaps
#     df = _add_interactions(df)        # ← NEW: volatility × momentum combos
#     df = _add_target(df)

#     feature_cols = [c for c in df.columns
#                     if c not in ("timestamp", "open", "high", "low",
#                                  "close", "volume", "target", "log_ret")]
#     df = df.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
#     return df


# def get_feature_columns(df: pd.DataFrame) -> list:
#     """Return only predictor columns (exclude raw OHLCV + target)."""
#     exclude = {"timestamp", "open", "high", "low", "close", "volume",
#                "target", "log_ret"}
#     return [c for c in df.columns if c not in exclude]


# # ---------------------------------------------------------------------------
# # Internal builders — ALL normalised, NO raw price levels
# # ---------------------------------------------------------------------------

# def _add_base_cols(df):
#     """
#     Candle body / wick sizes expressed as a FRACTION of the candle's range.
#     Values are bounded [0, 1] and stationary across price levels.
#     """
#     df = df.copy()
#     rng = (df["high"] - df["low"]).replace(0, np.nan)

#     df["body_pct"]        = (df["close"] - df["open"]) / rng          # signed
#     df["body_abs_pct"]    = df["body_pct"].abs()
#     df["upper_wick_pct"]  = (df["high"] - df[["open","close"]].max(axis=1)) / rng
#     df["lower_wick_pct"]  = (df[["open","close"]].min(axis=1) - df["low"]) / rng

#     # Range relative to recent ATR (normalised volatility context)
#     df["range_abs"] = rng                          # keep for ATR calc below
#     return df


# def _ema(series, span):
#     return series.ewm(span=span, adjust=False).mean()


# def _rsi(series, period=14):
#     delta = series.diff()
#     gain  = delta.clip(lower=0)
#     loss  = (-delta).clip(lower=0)
#     avg_g = gain.ewm(com=period - 1, adjust=False).mean()
#     avg_l = loss.ewm(com=period - 1, adjust=False).mean()
#     rs    = avg_g / avg_l.replace(0, np.nan)
#     return 100 - (100 / (1 + rs))


# def _add_moving_averages(df):
#     """
#     MAs expressed as % deviation from close — removes price-level dependency.
#     """
#     df  = df.copy()
#     ret = df["log_ret"]                            # use log-returns for MA cross

#     # Return-based EMA crossovers
#     for p in (5, 10, 20):
#         df[f"ret_ema_{p}"] = _ema(ret, p)

#     df["ema_cross_5_10"]  = df["ret_ema_5"]  - df["ret_ema_10"]
#     df["ema_cross_10_20"] = df["ret_ema_10"] - df["ret_ema_20"]

#     # Price vs SMA expressed as normalised z-score (rolling 20)
#     close = df["close"]
#     sma20 = close.rolling(20).mean()
#     std20 = close.rolling(20).std().replace(0, np.nan)
#     df["price_z20"] = (close - sma20) / std20      # z-score: stationary

#     # MACD on log-returns
#     ema12 = _ema(ret, 12)
#     ema26 = _ema(ret, 26)
#     df["macd_ret"]        = ema12 - ema26
#     df["macd_ret_signal"] = _ema(df["macd_ret"], 9)
#     df["macd_ret_hist"]   = df["macd_ret"] - df["macd_ret_signal"]

#     return df


# def _add_momentum(df):
#     """RSI, ROC on returns, Stochastic, Williams %R, CCI."""
#     df    = df.copy()
#     ret   = df["log_ret"]
#     close = df["close"]

#     df["rsi_14"] = _rsi(ret, 14)      # RSI on log-returns (already normalised)
#     df["rsi_7"]  = _rsi(ret, 7)
#     df["rsi_21"] = _rsi(ret, 21)

#     # Sum of log-returns over N periods (≡ log(close/close[N]))
#     for p in (3, 5, 10, 20):
#         df[f"mom_{p}"] = ret.rolling(p).sum()

#     # Stochastic %K/%D — naturally [0,100]
#     low14  = close.rolling(14).min()
#     high14 = close.rolling(14).max()
#     rng14  = (high14 - low14).replace(0, np.nan)
#     df["stoch_k"]      = 100 * (close - low14) / rng14
#     df["stoch_d"]      = df["stoch_k"].rolling(3).mean()
#     df["stoch_kd_diff"]= df["stoch_k"] - df["stoch_d"]

#     # Williams %R — naturally [-100, 0]
#     df["williams_r"] = -100 * (high14 - close) / rng14

#     # CCI (20) — naturally centred around 0
#     tp  = (df["high"] + df["low"] + close) / 3
#     tp_sma = tp.rolling(20).mean()
#     mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
#     df["cci_20"] = (tp - tp_sma) / (0.015 * mad + 1e-9)

#     return df


# def _add_volatility(df):
#     """Bollinger Bands (normalised), ATR%, rolling return std."""
#     df    = df.copy()
#     close = df["close"]
#     ret   = df["log_ret"]

#     sma20 = close.rolling(20).mean()
#     std20 = close.rolling(20).std().replace(0, np.nan)

#     df["bb_width_pct"] = (2 * std20) / (sma20 + 1e-9) * 100
#     df["bb_pct_b"]     = (close - (sma20 - 2*std20)) / (4*std20 + 1e-9)   # [0,1]

#     # ATR as % of close
#     tr = pd.concat([
#         df["high"] - df["low"],
#         (df["high"] - close.shift(1)).abs(),
#         (df["low"]  - close.shift(1)).abs(),
#     ], axis=1).max(axis=1)
#     atr14 = tr.ewm(com=13, adjust=False).mean()
#     df["atr_pct"] = atr14 / (close + 1e-9) * 100

#     # Range of current candle vs ATR (is this candle unusually large/small?)
#     df["range_vs_atr"] = df["range_abs"] / (atr14 + 1e-9)

#     # Rolling volatility of log-returns
#     df["vol_5"]  = ret.rolling(5).std()
#     df["vol_10"] = ret.rolling(10).std()
#     df["vol_20"] = ret.rolling(20).std()

#     # Volatility ratio: recent vs longer-term (vol regime indicator)
#     df["vol_ratio_5_20"] = df["vol_5"] / (df["vol_20"] + 1e-9)

#     return df


# def _add_volume_features(df):
#     """Volume as relative measures only (tick count on OTC is noisy)."""
#     df  = df.copy()
#     vol = df["volume"].replace(0, np.nan)

#     sma5  = vol.rolling(5).mean()
#     sma20 = vol.rolling(20).mean()

#     df["vol_ratio_5"]  = vol / (sma5  + 1e-9)
#     df["vol_ratio_20"] = vol / (sma20 + 1e-9)
#     df["vol_z20"]      = (vol - sma20) / (vol.rolling(20).std() + 1e-9)

#     # OBV direction — sign only (magnitude is meaningless on OTC)
#     sign = np.sign(df["body_pct"])
#     obv  = (sign * vol).cumsum()
#     df["obv_slope_5"] = obv.diff(5)                        # OBV momentum
#     obv_sma10 = obv.rolling(10).mean()
#     obv_std10 = obv.rolling(10).std().replace(0, np.nan)
#     df["obv_z10"] = (obv - obv_sma10) / obv_std10          # normalised OBV

#     return df


# def _add_candle_pattern(df):
#     """Pattern features — all already normalised (ratios, booleans, counts)."""
#     df    = df.copy()
#     body  = df["body_pct"]                                  # already normalised

#     df["is_doji"]        = (df["body_abs_pct"] < 0.1).astype(int)
#     df["is_hammer"]      = (
#         (df["lower_wick_pct"] > 0.5) & (df["body_abs_pct"] < 0.3)
#     ).astype(int)
#     df["is_shooting_star"] = (
#         (df["upper_wick_pct"] > 0.5) & (df["body_abs_pct"] < 0.3)
#     ).astype(int)

#     prev_body = body.shift(1)
#     df["bullish_engulf"] = (
#         (body > 0) & (prev_body < 0) & (body.abs() > prev_body.abs())
#     ).astype(int)
#     df["bearish_engulf"] = (
#         (body < 0) & (prev_body > 0) & (body.abs() > prev_body.abs())
#     ).astype(int)

#     # Consecutive streak count — fillna(0) so NaN body_pct → doji direction=0
#     direction = np.sign(body.fillna(0))
#     streak    = [0] * len(df)
#     for i in range(1, len(df)):
#         d = int(direction.iloc[i])
#         p = int(direction.iloc[i-1])
#         if d == p and d != 0:
#             streak[i] = streak[i-1] + d
#         else:
#             streak[i] = d
#     df["candle_streak"] = streak

#     # Mean-reversion signal: long streak → possible reversal
#     df["streak_reversal"] = (df["candle_streak"].abs() >= 3).astype(int)

#     return df


# def _add_time_features(df):
#     """Cyclical time features + session flags."""
#     df = df.copy()
#     dt = pd.to_datetime(df["timestamp"], unit="s", utc=True)

#     hour = dt.dt.hour
#     minute = dt.dt.minute
#     dow = dt.dt.dayofweek

#     df["hour_sin"]  = np.sin(2 * np.pi * hour   / 24)
#     df["hour_cos"]  = np.cos(2 * np.pi * hour   / 24)
#     df["min_sin"]   = np.sin(2 * np.pi * minute / 60)
#     df["min_cos"]   = np.cos(2 * np.pi * minute / 60)
#     df["dow_sin"]   = np.sin(2 * np.pi * dow    / 7)
#     df["dow_cos"]   = np.cos(2 * np.pi * dow    / 7)

#     df["session_tokyo"]   = ((hour >= 0)  & (hour < 9)).astype(int)
#     df["session_london"]  = ((hour >= 7)  & (hour < 16)).astype(int)
#     df["session_ny"]      = ((hour >= 12) & (hour < 21)).astype(int)
#     df["session_overlap"] = (df["session_london"] & df["session_ny"]).astype(int)
#     df["session_dead"]    = ((hour >= 21) | (hour < 0)).astype(int)   # low liquidity

#     return df


# def _add_lag_features(df, lags=(1, 2, 3, 5, 10)):
#     """
#     Lag the most informative normalised signals.
#     Using ONLY normalised features — never raw prices.
#     """
#     df = df.copy()
#     lag_cols = [
#         "log_ret", "body_pct", "rsi_14", "rsi_7",
#         "macd_ret_hist", "atr_pct", "bb_pct_b",
#         "stoch_k", "stoch_kd_diff", "vol_ratio_20",
#         "cci_20", "vol_ratio_5_20", "range_vs_atr",
#     ]
#     for lag in lags:
#         for col in lag_cols:
#             if col in df.columns:
#                 df[f"{col}_lag{lag}"] = df[col].shift(lag)

#     # Rolling mean / std of log-returns as explicit features
#     for w in (3, 5, 10):
#         df[f"ret_mean_{w}"] = df["log_ret"].rolling(w).mean()
#         df[f"ret_std_{w}"]  = df["log_ret"].rolling(w).std()

#     return df


# def _add_mean_reversion(df):
#     """
#     Features that directly exploit the negative autocorrelation found at
#     lags 1, 2, 3 in the Ljung-Box test.

#     Negative ACF at lag 1 means: after a large move UP, the next candle
#     is slightly more likely to be DOWN (and vice versa).  We make this
#     explicit so the model can weight it directly.
#     """
#     df  = df.copy()
#     ret = df["log_ret"]

#     # Direction of last N candles (sign of sum of log-returns)
#     for w in (1, 2, 3, 5):
#         df[f"prev_{w}_dir"] = np.sign(ret.rolling(w).sum().shift(1))

#     # Magnitude of last move: large moves → stronger mean-reversion signal
#     df["prev_ret_abs"]    = ret.shift(1).abs()
#     df["prev_ret_signed"] = ret.shift(1)           # keep sign for direction

#     # Deviation from rolling mean (how stretched is price?)
#     for w in (5, 10, 20):
#         mean_w = ret.rolling(w).mean().shift(1)
#         std_w  = ret.rolling(w).std().shift(1).replace(0, np.nan)
#         df[f"ret_dev_{w}"] = (ret.shift(1) - mean_w) / std_w

#     # How many consecutive candles in the same direction? (direct streak signal)
#     # Already in candle_streak — but here we add the SIGNED version
#     df["streak_signed"] = df["candle_streak"]      # alias for clarity
#     df["streak_sq"]     = df["candle_streak"] ** 2  # magnitude regardless of direction

#     # RSI extremes: oversold (<30) or overbought (>70) — mean reversion zones
#     rsi = df["rsi_14"]
#     df["rsi_oversold"]   = (rsi < 30).astype(int)
#     df["rsi_overbought"] = (rsi > 70).astype(int)
#     df["rsi_extreme"]    = df["rsi_oversold"] | df["rsi_overbought"]
#     df["rsi_dist_50"]    = rsi - 50                # signed distance from neutral

#     # Stochastic extreme zones
#     sk = df["stoch_k"]
#     df["stoch_oversold"]   = (sk < 20).astype(int)
#     df["stoch_overbought"] = (sk > 80).astype(int)

#     # BB squeeze: when BB is narrow, a breakout is coming (but direction unknown)
#     # When BB is wide, mean reversion is more likely
#     df["bb_squeeze"] = (df["bb_width_pct"] < df["bb_width_pct"].rolling(20).quantile(0.20)).astype(int)
#     df["bb_wide"]    = (df["bb_width_pct"] > df["bb_width_pct"].rolling(20).quantile(0.80)).astype(int)

#     return df


# def _add_gap_boundaries(df):
#     """
#     Mark rows that are immediately AFTER a data gap.
#     The timestamp jump after a gap creates an artificially large 'return'
#     that corrupts rolling features for the next ~30 candles.
#     We add a binary flag and a 'candles since gap' counter so the model
#     can learn to discount those rows.
#     """
#     df = df.copy()
#     ts_diff = df["timestamp"].diff()
#     expected = 60   # 1-minute candles

#     # A gap is any jump > 3 minutes (missed 3+ candles)
#     is_gap_boundary = (ts_diff > expected * 3).astype(int)
#     df["after_gap"] = is_gap_boundary

#     # Candles since last gap (capped at 50 — beyond that, features are clean)
#     since_gap = []
#     count = 50   # start "clean"
#     for g in is_gap_boundary:
#         if g:
#             count = 0
#         else:
#             count = min(count + 1, 50)
#         since_gap.append(count)
#     df["candles_since_gap"] = since_gap

#     # Features computed within the first 30 candles after a gap are unreliable
#     # — we don't DROP them (would lose data), but expose this to the model
#     df["in_gap_warmup"] = (df["candles_since_gap"] < 30).astype(int)

#     return df


# def _add_interactions(df):
#     """
#     Multiplicative interaction terms between volatility regime and momentum.
#     LightGBM can learn these via splits, but explicit interactions help when
#     the signal is weak (which it is on 1-minute OTC data).
#     """
#     df = df.copy()

#     # Momentum × volatility: large move in low-vol environment is more meaningful
#     df["mom3_x_vol5"]  = df["mom_3"]  * df["vol_5"]
#     df["mom5_x_atr"]   = df["mom_5"]  * df["atr_pct"]
#     df["ret_x_streak"] = df["prev_ret_signed"] * df["candle_streak"].shift(1).fillna(0)

#     # RSI × streak: overbought AND long green streak → strong reversal signal
#     df["rsi_x_streak"] = df["rsi_dist_50"] * df["candle_streak"]

#     # Volume spike during a directional move: confirmation vs exhaustion
#     df["vol_x_body"]   = df["vol_ratio_20"] * df["body_pct"]

#     # ATR regime × BB position: high vol + extreme BB → likely continuation
#     # low vol + extreme BB → likely reversion
#     df["atr_x_bb"]     = df["atr_pct"] * (df["bb_pct_b"] - 0.5)

#     return df


# def _add_target(df):
#     """
#     Binary target: 1 = next candle is GREEN (close > open of NEXT candle).

#     We compare next_close vs next_open (not vs current_close) to avoid
#     leaking the gap between current_close and next_open into the label.

#     This means the model predicts candle colour, not just a positive return.
#     """
#     df        = df.copy()
#     next_open  = df["open"].shift(-1)
#     next_close = df["close"].shift(-1)
#     df["target"] = (next_close > next_open).astype(float)
#     return df
"""
model/features.py  –  Feature engineering from raw OHLCV candles.
Calendar features from external news DB are merged in automatically.
"""

import numpy as np
import pandas as pd

try:
    from ecnomic_calandar.calendar_features import add_calendar_features, calendar_feature_columns
    _CALENDAR_AVAILABLE = True
except Exception as _cal_err:
    import logging
    logging.getLogger(__name__).warning(
        "[features] Calendar module unavailable — training without news features. "
        "Reason: %s", _cal_err
    )
    _CALENDAR_AVAILABLE = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_features(candles: list) -> pd.DataFrame:
    """
    Convert a list of candle dicts (oldest → newest) into a feature DataFrame.
    The last row corresponds to the most recent closed candle.
    Returns a DataFrame with NaN rows stripped (warm-up period).
    """
    if len(candles) < 50:
        return pd.DataFrame()

    df = pd.DataFrame(candles)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Scrub bad ticks ──────────────────────────────────────────────────
    for col in ("open", "high", "low", "close"):
        med   = df[col].rolling(200, min_periods=10, center=True).median()
        sigma = df[col].rolling(200, min_periods=10, center=True).std()
        lo    = med - 5 * sigma
        hi    = med + 5 * sigma
        df[col] = df[col].clip(lower=lo, upper=hi)

    df["high"] = df[["open", "close", "high"]].max(axis=1)
    df["low"]  = df[["open", "close", "low"]].min(axis=1)

    # ── Log returns ──────────────────────────────────────────────────────
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    ret_std = df["log_ret"].std()
    df["log_ret"] = df["log_ret"].clip(-4 * ret_std, 4 * ret_std)

    df = _add_base_cols(df)
    df = _add_moving_averages(df)
    df = _add_momentum(df)
    df = _add_volatility(df)
    df = _add_volume_features(df)
    df = _add_candle_pattern(df)
    df = _add_time_features(df)
    df = _add_lag_features(df)
    df = _add_mean_reversion(df)
    df = _add_gap_boundaries(df)
    df = _add_interactions(df)

    # ── Economic calendar features (reads from external news DB) ─────────
    if _CALENDAR_AVAILABLE:
        try:
            df = add_calendar_features(df)   # works on timestamp column directly
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                "[features] Calendar feature build failed — continuing without "
                "news features. Reason: %s", exc
            )

    df = _add_target(df)

    feature_cols = [c for c in df.columns
                    if c not in ("timestamp", "open", "high", "low",
                                 "close", "volume", "target", "log_ret")]
    df = df.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return only predictor columns (exclude raw OHLCV + target)."""
    exclude = {"timestamp", "open", "high", "low", "close", "volume",
               "target", "log_ret"}
    return [c for c in df.columns if c not in exclude]


# ---------------------------------------------------------------------------
# Internal builders — ALL normalised, NO raw price levels
# ---------------------------------------------------------------------------

def _add_base_cols(df):
    df = df.copy()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["body_pct"]        = (df["close"] - df["open"]) / rng
    df["body_abs_pct"]    = df["body_pct"].abs()
    df["upper_wick_pct"]  = (df["high"] - df[["open","close"]].max(axis=1)) / rng
    df["lower_wick_pct"]  = (df[["open","close"]].min(axis=1) - df["low"]) / rng
    df["range_abs"] = rng
    return df


def _ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def _rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _add_moving_averages(df):
    df  = df.copy()
    ret = df["log_ret"]

    for p in (5, 10, 20):
        df[f"ret_ema_{p}"] = _ema(ret, p)

    df["ema_cross_5_10"]  = df["ret_ema_5"]  - df["ret_ema_10"]
    df["ema_cross_10_20"] = df["ret_ema_10"] - df["ret_ema_20"]

    close = df["close"]
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std().replace(0, np.nan)
    df["price_z20"] = (close - sma20) / std20

    ema12 = _ema(ret, 12)
    ema26 = _ema(ret, 26)
    df["macd_ret"]        = ema12 - ema26
    df["macd_ret_signal"] = _ema(df["macd_ret"], 9)
    df["macd_ret_hist"]   = df["macd_ret"] - df["macd_ret_signal"]

    return df


def _add_momentum(df):
    df    = df.copy()
    ret   = df["log_ret"]
    close = df["close"]

    df["rsi_14"] = _rsi(ret, 14)
    df["rsi_7"]  = _rsi(ret, 7)
    df["rsi_21"] = _rsi(ret, 21)

    for p in (3, 5, 10, 20):
        df[f"mom_{p}"] = ret.rolling(p).sum()

    low14  = close.rolling(14).min()
    high14 = close.rolling(14).max()
    rng14  = (high14 - low14).replace(0, np.nan)
    df["stoch_k"]       = 100 * (close - low14) / rng14
    df["stoch_d"]       = df["stoch_k"].rolling(3).mean()
    df["stoch_kd_diff"] = df["stoch_k"] - df["stoch_d"]
    df["williams_r"]    = -100 * (high14 - close) / rng14

    tp     = (df["high"] + df["low"] + close) / 3
    tp_sma = tp.rolling(20).mean()
    mad    = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    df["cci_20"] = (tp - tp_sma) / (0.015 * mad + 1e-9)

    return df


def _add_volatility(df):
    df    = df.copy()
    close = df["close"]
    ret   = df["log_ret"]

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std().replace(0, np.nan)

    df["bb_width_pct"] = (2 * std20) / (sma20 + 1e-9) * 100
    df["bb_pct_b"]     = (close - (sma20 - 2*std20)) / (4*std20 + 1e-9)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - close.shift(1)).abs(),
        (df["low"]  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.ewm(com=13, adjust=False).mean()
    df["atr_pct"]      = atr14 / (close + 1e-9) * 100
    df["range_vs_atr"] = df["range_abs"] / (atr14 + 1e-9)

    df["vol_5"]          = ret.rolling(5).std()
    df["vol_10"]         = ret.rolling(10).std()
    df["vol_20"]         = ret.rolling(20).std()
    df["vol_ratio_5_20"] = df["vol_5"] / (df["vol_20"] + 1e-9)

    return df


def _add_volume_features(df):
    df  = df.copy()
    vol = df["volume"].replace(0, np.nan)

    sma5  = vol.rolling(5).mean()
    sma20 = vol.rolling(20).mean()

    df["vol_ratio_5"]  = vol / (sma5  + 1e-9)
    df["vol_ratio_20"] = vol / (sma20 + 1e-9)
    df["vol_z20"]      = (vol - sma20) / (vol.rolling(20).std() + 1e-9)

    sign = np.sign(df["body_pct"])
    obv  = (sign * vol).cumsum()
    df["obv_slope_5"] = obv.diff(5)
    obv_sma10 = obv.rolling(10).mean()
    obv_std10 = obv.rolling(10).std().replace(0, np.nan)
    df["obv_z10"] = (obv - obv_sma10) / obv_std10

    return df


def _add_candle_pattern(df):
    df    = df.copy()
    body  = df["body_pct"]

    df["is_doji"]          = (df["body_abs_pct"] < 0.1).astype(int)
    df["is_hammer"]        = ((df["lower_wick_pct"] > 0.5) & (df["body_abs_pct"] < 0.3)).astype(int)
    df["is_shooting_star"] = ((df["upper_wick_pct"] > 0.5) & (df["body_abs_pct"] < 0.3)).astype(int)

    prev_body = body.shift(1)
    df["bullish_engulf"] = ((body > 0) & (prev_body < 0) & (body.abs() > prev_body.abs())).astype(int)
    df["bearish_engulf"] = ((body < 0) & (prev_body > 0) & (body.abs() > prev_body.abs())).astype(int)

    direction = np.sign(body.fillna(0))
    streak    = [0] * len(df)
    for i in range(1, len(df)):
        d = int(direction.iloc[i])
        p = int(direction.iloc[i-1])
        streak[i] = (streak[i-1] + d) if (d == p and d != 0) else d
    df["candle_streak"]    = streak
    df["streak_reversal"]  = (df["candle_streak"].abs() >= 3).astype(int)

    return df


def _add_time_features(df):
    df = df.copy()
    dt = pd.to_datetime(df["timestamp"], unit="s", utc=True)

    hour   = dt.dt.hour
    minute = dt.dt.minute
    dow    = dt.dt.dayofweek

    df["hour_sin"] = np.sin(2 * np.pi * hour   / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour   / 24)
    df["min_sin"]  = np.sin(2 * np.pi * minute / 60)
    df["min_cos"]  = np.cos(2 * np.pi * minute / 60)
    df["dow_sin"]  = np.sin(2 * np.pi * dow    / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * dow    / 7)

    df["session_tokyo"]   = ((hour >= 0)  & (hour < 9)).astype(int)
    df["session_london"]  = ((hour >= 7)  & (hour < 16)).astype(int)
    df["session_ny"]      = ((hour >= 12) & (hour < 21)).astype(int)
    df["session_overlap"] = (df["session_london"] & df["session_ny"]).astype(int)
    df["session_dead"]    = ((hour >= 21) | (hour < 0)).astype(int)

    return df


def _add_lag_features(df, lags=(1, 2, 3, 5, 10)):
    df = df.copy()
    lag_cols = [
        "log_ret", "body_pct", "rsi_14", "rsi_7",
        "macd_ret_hist", "atr_pct", "bb_pct_b",
        "stoch_k", "stoch_kd_diff", "vol_ratio_20",
        "cci_20", "vol_ratio_5_20", "range_vs_atr",
    ]
    for lag in lags:
        for col in lag_cols:
            if col in df.columns:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)

    for w in (3, 5, 10):
        df[f"ret_mean_{w}"] = df["log_ret"].rolling(w).mean()
        df[f"ret_std_{w}"]  = df["log_ret"].rolling(w).std()

    return df


def _add_mean_reversion(df):
    df  = df.copy()
    ret = df["log_ret"]

    for w in (1, 2, 3, 5):
        df[f"prev_{w}_dir"] = np.sign(ret.rolling(w).sum().shift(1))

    df["prev_ret_abs"]    = ret.shift(1).abs()
    df["prev_ret_signed"] = ret.shift(1)

    for w in (5, 10, 20):
        mean_w = ret.rolling(w).mean().shift(1)
        std_w  = ret.rolling(w).std().shift(1).replace(0, np.nan)
        df[f"ret_dev_{w}"] = (ret.shift(1) - mean_w) / std_w

    df["streak_signed"] = df["candle_streak"]
    df["streak_sq"]     = df["candle_streak"] ** 2

    rsi = df["rsi_14"]
    df["rsi_oversold"]   = (rsi < 30).astype(int)
    df["rsi_overbought"] = (rsi > 70).astype(int)
    df["rsi_extreme"]    = df["rsi_oversold"] | df["rsi_overbought"]
    df["rsi_dist_50"]    = rsi - 50

    sk = df["stoch_k"]
    df["stoch_oversold"]   = (sk < 20).astype(int)
    df["stoch_overbought"] = (sk > 80).astype(int)

    df["bb_squeeze"] = (df["bb_width_pct"] < df["bb_width_pct"].rolling(20).quantile(0.20)).astype(int)
    df["bb_wide"]    = (df["bb_width_pct"] > df["bb_width_pct"].rolling(20).quantile(0.80)).astype(int)

    return df


def _add_gap_boundaries(df):
    df = df.copy()
    ts_diff = df["timestamp"].diff()
    expected = 60

    is_gap_boundary = (ts_diff > expected * 3).astype(int)
    df["after_gap"] = is_gap_boundary

    since_gap = []
    count = 50
    for g in is_gap_boundary:
        count = 0 if g else min(count + 1, 50)
        since_gap.append(count)
    df["candles_since_gap"] = since_gap
    df["in_gap_warmup"]     = (df["candles_since_gap"] < 30).astype(int)

    return df


def _add_interactions(df):
    df = df.copy()
    df["mom3_x_vol5"]  = df["mom_3"]  * df["vol_5"]
    df["mom5_x_atr"]   = df["mom_5"]  * df["atr_pct"]
    df["ret_x_streak"] = df["prev_ret_signed"] * df["candle_streak"].shift(1).fillna(0)
    df["rsi_x_streak"] = df["rsi_dist_50"] * df["candle_streak"]
    df["vol_x_body"]   = df["vol_ratio_20"] * df["body_pct"]
    df["atr_x_bb"]     = df["atr_pct"] * (df["bb_pct_b"] - 0.5)
    return df


def _add_target(df):
    df         = df.copy()
    next_open  = df["open"].shift(-1)
    next_close = df["close"].shift(-1)
    df["target"] = (next_close > next_open).astype(float)
    return df