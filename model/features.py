"""
model/features.py
=================
Production-grade feature engineering from raw OHLCV candles.

Implements all 24 feature groups:
  1.  Raw Candle Features
  2.  Price Change Features
  3.  Return Features
  4.  Moving Average Features (SMA, EMA, distance, trend flags)
  5.  Volatility Features (ATR, range stats, volatility ratios)
  6.  RSI Features (7/14/21 + states)
  7.  MACD Features (line, signal, histogram, crosses)
  8.  Bollinger Band Features
  9.  Stochastic Features
  10. Market Structure Features (HH/HL/LH/LL + state)
  11. Swing Features (last swing high/low + distances)
  12. Breakout Features
  13. Liquidity Features (equal highs/lows, double/triple tops/bottoms)
  14. Liquidity Sweep Features (fake breakouts, stop hunts)
  15. Consecutive Candle Features
  16. Candlestick Pattern Features (binary flags)
  17. Session Features (Tokyo / London / New York)
  18. Time Features (hour, minute, DOW, week, month, quarter)
  19. Statistical Features (rolling mean/std/min/max)
  20. Support / Resistance Features
  21. Sequence Features  ← shape helpers only (LSTM packing done externally)
  22. News / Calendar Features (merged from external news DB)
  23. Prediction Confidence Features  ← placeholders set after model inference
  24. Multi-Timeframe (HTF) Context  ← M5, M10, M15, M30, H1 summary

All price-level features are NORMALISED (divided by ATR or price) to be
scale-invariant across different instruments and time periods.

Author  : Production Bot
Updated : 2026-06
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

# ── Optional economic calendar integration ───────────────────────────────────
try:
    from ecnomic_calandar.calendar_features import (
        add_calendar_features,
        calendar_feature_columns,
    )
    _CALENDAR_AVAILABLE = True
except Exception as _cal_err:
    logging.getLogger(__name__).warning(
        "[features] Calendar module unavailable — training without news features. "
        "Reason: %s", _cal_err
    )
    _CALENDAR_AVAILABLE = False

# ── Optional multi-timeframe (HTF) integration ───────────────────────────────
try:
    from model.htf_features import build_htf_features
    _HTF_AVAILABLE = True
except Exception as _htf_err:
    logging.getLogger(__name__).warning(
        "[features] HTF module unavailable — training without multi-timeframe "
        "features. Reason: %s", _htf_err
    )
    _HTF_AVAILABLE = False


log = logging.getLogger(__name__)

# ============================================================================
# PUBLIC API
# ============================================================================

def build_features(candles: list) -> pd.DataFrame:
    """
    Convert a list of candle dicts (oldest → newest) into a full feature
    DataFrame.  The last row corresponds to the most recent closed candle.

    Parameters
    ----------
    candles : list of dict
        Each dict must have: timestamp, open, high, low, close, volume

    Returns
    -------
    pd.DataFrame
        All feature columns + 'target' column (next candle direction).
        NaN warm-up rows are stripped.  Empty DataFrame on failure.
    """
    if len(candles) < 50:
        log.warning("[features] Need ≥50 candles, got %d", len(candles))
        return pd.DataFrame()

    df = pd.DataFrame(candles)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── 0. Scrub bad ticks (spike filter) ───────────────────────────────
    df = _scrub_price_spikes(df)

    # ── Log returns (used internally throughout) ─────────────────────────
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    ret_std = df["log_ret"].std()
    df["log_ret"] = df["log_ret"].clip(-4 * ret_std, 4 * ret_std)

    # ── Feature groups ───────────────────────────────────────────────────
    df = _add_raw_candle_features(df)          # Group  1
    df = _add_price_change_features(df)        # Group  2
    df = _add_return_features(df)              # Group  3
    df = _add_moving_average_features(df)      # Group  4
    df = _add_volatility_features(df)          # Group  5
    df = _add_rsi_features(df)                 # Group  6
    df = _add_macd_features(df)                # Group  7
    df = _add_bollinger_features(df)           # Group  8
    df = _add_stochastic_features(df)          # Group  9
    df = _add_structure_features(df)           # Group 10
    df = _add_swing_features(df)               # Group 11
    df = _add_breakout_features(df)            # Group 12
    df = _add_liquidity_features(df)           # Group 13
    df = _add_liquidity_sweep_features(df)     # Group 14
    df = _add_consecutive_candle_features(df)  # Group 15
    df = _add_candlestick_patterns(df)         # Group 16
    df = _add_session_features(df)             # Group 17
    df = _add_time_features(df)                # Group 18
    df = _add_statistical_features(df)         # Group 19
    df = _add_support_resistance_features(df)  # Group 20
    # Group 21 (Sequence) — shape helpers; LSTM packing done externally
    # Group 23 (Prediction Confidence) — filled after model inference

    # ── Group 24: Multi-Timeframe (HTF) context ──────────────────────────
    # Resamples M1 → M5, M10, M15, M30, H1 in memory and merges ~22
    # summary features per timeframe using merge_asof(direction="backward").
    # No look-ahead bias: each M1 row only sees HTF candles already open.
    # All HTF EMAs use min_periods=1 so short series (predict time with
    # only a few H1 bars) never produce NaN and block prediction.
    # Raw OHLCV columns must still be present at this point — they are.
    if _HTF_AVAILABLE:
        try:
            df = build_htf_features(df, timeframes=["5m", "10m", "15m", "30m", "1h"])
        except Exception as exc:
            log.warning(
                "[features] HTF feature build failed — continuing without "
                "multi-timeframe features. Reason: %s", exc
            )

    # ── Group 22: Economic calendar (external news DB) ───────────────────
    if _CALENDAR_AVAILABLE:
        try:
            df = add_calendar_features(df)
        except Exception as exc:
            log.warning(
                "[features] Calendar feature build failed — continuing without "
                "news features. Reason: %s", exc
            )

    # ── Gap-boundary helpers (internal quality flag) ─────────────────────
    df = _add_gap_boundaries(df)

    # ── Interaction terms ────────────────────────────────────────────────
    df = _add_interactions(df)

    # ── Lag features ────────────────────────────────────────────────────
    df = _add_lag_features(df)

    # ── Prediction confidence placeholders (Group 23) ────────────────────
    df = _add_prediction_confidence_placeholders(df)

    # ── Target variable ──────────────────────────────────────────────────
    df = _add_target(df)

    # ── Strip NaN warm-up rows ───────────────────────────────────────────
    feature_cols = get_feature_columns(df)
    df = df.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)

    total_feats = len(feature_cols)
    log.info(
        "[features] Built %d rows × %d features  (target green_rate=%.3f)",
        len(df), total_feats,
        df["target"].mean() if len(df) > 0 else float("nan"),
    )
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return only predictor columns (excludes raw OHLCV, timestamp, target)."""
    exclude = {
        "timestamp", "open", "high", "low", "close", "volume",
        "target", "log_ret",
    }
    return [c for c in df.columns if c not in exclude]


def get_sequence_columns() -> list[str]:
    """
    Columns to include per time-step when building LSTM / Transformer
    sequences (Group 21).  The caller stacks the last N rows of these
    columns into a 3-D array of shape (batch, seq_len, n_features).
    """
    return [
        "open", "high", "low", "close", "volume",
        "ema_20", "atr_pct", "rsi_14", "bullish_structure",
    ]


# ============================================================================
# INTERNAL HELPERS
# ============================================================================

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi_calc(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"]  - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()


# ============================================================================
# GROUP 0 — SPIKE FILTER
# ============================================================================

def _scrub_price_spikes(df: pd.DataFrame) -> pd.DataFrame:
    """Remove price spikes using a rolling median ± 5σ filter."""
    df = df.copy()
    for col in ("open", "high", "low", "close"):
        med   = df[col].rolling(200, min_periods=10, center=True).median()
        sigma = df[col].rolling(200, min_periods=10, center=True).std()
        df[col] = df[col].clip(lower=med - 5 * sigma, upper=med + 5 * sigma)
    # Enforce OHLC consistency
    df["high"] = df[["open", "close", "high"]].max(axis=1)
    df["low"]  = df[["open", "close", "low"]].min(axis=1)
    return df


# ============================================================================
# GROUP 1 — RAW CANDLE FEATURES
# ============================================================================

def _add_raw_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 1: Raw candle shape metrics.
    All ratios are normalised to [0, 1] using the candle range as denominator.

    Features:
        body_size          — absolute distance between open and close
        candle_range       — high - low
        upper_wick         — distance from body top to high
        lower_wick         — distance from body bottom to low
        body_ratio         — body_size / candle_range
        upper_wick_ratio   — upper_wick / candle_range
        lower_wick_ratio   — lower_wick / candle_range
        bullish            — 1 if close > open
        bearish            — 1 if close < open
        body_pct           — signed body / range  (-1 to +1)
        body_abs_pct       — |body_pct|
        upper_wick_pct     — upper_wick / range
        lower_wick_pct     — lower_wick / range
        range_abs          — raw high - low (used as denominator later)
    """
    df = df.copy()
    rng = (df["high"] - df["low"]).replace(0, np.nan)

    df["body_size"]        = (df["close"] - df["open"]).abs()
    df["candle_range"]     = df["high"] - df["low"]
    df["upper_wick"]       = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"]       = df[["open", "close"]].min(axis=1) - df["low"]
    df["body_ratio"]       = df["body_size"]  / rng
    df["upper_wick_ratio"] = df["upper_wick"] / rng
    df["lower_wick_ratio"] = df["lower_wick"] / rng
    df["bullish"]          = (df["close"] > df["open"]).astype(int)
    df["bearish"]          = (df["close"] < df["open"]).astype(int)

    # Extended normalised variants
    df["body_pct"]       = (df["close"] - df["open"]) / rng   # signed
    df["body_abs_pct"]   = df["body_pct"].abs()
    df["upper_wick_pct"] = df["upper_wick"] / rng
    df["lower_wick_pct"] = df["lower_wick"] / rng
    df["range_abs"]      = rng

    return df


# ============================================================================
# GROUP 2 — PRICE CHANGE FEATURES
# ============================================================================

def _add_price_change_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 2: Absolute close-to-close changes over N candles.
    Normalised by current ATR-14 to be scale-invariant.

    Features:
        close_change_1, 2, 3, 5, 10, 20
    """
    df    = df.copy()
    atr14 = _atr(df, 14).replace(0, np.nan)

    for n in (1, 2, 3, 5, 10, 20):
        raw = df["close"] - df["close"].shift(n)
        df[f"close_change_{n}"] = raw / atr14   # normalised by ATR

    return df


# ============================================================================
# GROUP 3 — RETURN FEATURES
# ============================================================================

def _add_return_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 3: Percentage-based log-returns over N candles.
    Formula: log(close / close_n)  — avoids look-ahead and is additive.

    Features:
        return_1, 3, 5, 10, 20
    """
    df = df.copy()
    for n in (1, 3, 5, 10, 20):
        df[f"return_{n}"] = np.log(df["close"] / df["close"].shift(n))
    return df


# ============================================================================
# GROUP 4 — MOVING AVERAGE FEATURES
# ============================================================================

def _add_moving_average_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 4: SMA, EMA, distance-to-MA, and trend flags.

    SMA features:  sma_5, 10, 20, 50, 100
    EMA features:  ema_5, 10, 20, 50, 100

    Distance features (normalised by close price):
        close_minus_ema5, 20, 50, 100  → stored as % of close

    Trend flags (boolean crossover states):
        ema5_gt_ema20, ema20_gt_ema50, ema50_gt_ema100
        ema5_lt_ema20, ema20_lt_ema50, ema50_lt_ema100

    MACD (on log-returns to avoid price-level dependency):
        macd_ret, macd_ret_signal, macd_ret_hist

    Z-score of close relative to 20-period SMA:
        price_z20
    """
    df    = df.copy()
    close = df["close"]

    # ── Simple Moving Averages ────────────────────────────────────────────
    for p in (5, 10, 20, 50, 100):
        df[f"sma_{p}"] = close.rolling(p).mean()

    # ── Exponential Moving Averages ───────────────────────────────────────
    for p in (5, 10, 20, 50, 100):
        df[f"ema_{p}"] = _ema(close, p)

    # ── Distance: close minus EMA (normalised as % of close) ─────────────
    for p in (5, 20, 50, 100):
        df[f"close_minus_ema{p}"] = (close - df[f"ema_{p}"]) / (close + 1e-9)

    # ── EMA crossover trend flags ─────────────────────────────────────────
    df["ema5_gt_ema20"]   = (df["ema_5"]  > df["ema_20"]).astype(int)
    df["ema20_gt_ema50"]  = (df["ema_20"] > df["ema_50"]).astype(int)
    df["ema50_gt_ema100"] = (df["ema_50"] > df["ema_100"]).astype(int)
    df["ema5_lt_ema20"]   = (df["ema_5"]  < df["ema_20"]).astype(int)
    df["ema20_lt_ema50"]  = (df["ema_20"] < df["ema_50"]).astype(int)
    df["ema50_lt_ema100"] = (df["ema_50"] < df["ema_100"]).astype(int)

    # ── MACD on log-returns (avoids raw price dependency) ────────────────
    ret = df["log_ret"]
    df["ret_ema_5"]       = _ema(ret, 5)
    df["ret_ema_10"]      = _ema(ret, 10)
    df["ret_ema_20"]      = _ema(ret, 20)
    df["ema_cross_5_10"]  = df["ret_ema_5"]  - df["ret_ema_10"]
    df["ema_cross_10_20"] = df["ret_ema_10"] - df["ret_ema_20"]

    # ── Price z-score relative to 20-period SMA ───────────────────────────
    sma20 = df["sma_20"]
    std20 = close.rolling(20).std().replace(0, np.nan)
    df["price_z20"] = (close - sma20) / std20

    return df


# ============================================================================
# GROUP 5 — VOLATILITY FEATURES
# ============================================================================

def _add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 5: ATR variants, range statistics, and volatility ratios.

    ATR features:
        atr_5, atr_14, atr_30  (absolute pip values)
        atr_pct                (atr_14 / close × 100  — normalised)

    Range statistics (rolling average of high-low):
        range_mean_5, 10, 20, 50

    Volatility ratios (current range vs average range):
        volatility_ratio_5   = current_range / range_mean_5
        volatility_ratio_20  = current_range / range_mean_20
        volatility_ratio_50  = current_range / range_mean_50
        range_vs_atr         = candle_range / atr_14

    Rolling return std:
        vol_5, vol_10, vol_20
        vol_ratio_5_20       = vol_5 / vol_20
    """
    df    = df.copy()
    close = df["close"]
    rng   = df["range_abs"]    # set in Group 1

    # ── ATR variants ──────────────────────────────────────────────────────
    df["atr_5"]  = _atr(df, 5)
    df["atr_14"] = _atr(df, 14)
    df["atr_30"] = _atr(df, 30)
    df["atr_pct"] = df["atr_14"] / (close + 1e-9) * 100

    # ── Range statistics ──────────────────────────────────────────────────
    for p in (5, 10, 20, 50):
        df[f"range_mean_{p}"] = rng.rolling(p).mean()

    # ── Volatility ratios ─────────────────────────────────────────────────
    df["volatility_ratio_5"]  = rng / (df["range_mean_5"]  + 1e-9)
    df["volatility_ratio_20"] = rng / (df["range_mean_20"] + 1e-9)
    df["volatility_ratio_50"] = rng / (df["range_mean_50"] + 1e-9)
    df["range_vs_atr"]        = rng / (df["atr_14"] + 1e-9)

    # ── Rolling return volatility ─────────────────────────────────────────
    ret = df["log_ret"]
    df["vol_5"]          = ret.rolling(5).std()
    df["vol_10"]         = ret.rolling(10).std()
    df["vol_20"]         = ret.rolling(20).std()
    df["vol_ratio_5_20"] = df["vol_5"] / (df["vol_20"] + 1e-9)

    return df


# ============================================================================
# GROUP 6 — RSI FEATURES
# ============================================================================

def _add_rsi_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 6: Relative Strength Index variants and threshold states.

    RSI periods:
        rsi_7, rsi_14, rsi_21

    RSI state flags:
        rsi_overbought  — rsi_14 > 70
        rsi_oversold    — rsi_14 < 30
        rsi_above_50    — rsi_14 > 50
        rsi_below_50    — rsi_14 < 50
        rsi_dist_50     — rsi_14 - 50  (continuous signed distance)
        rsi_extreme     — overbought OR oversold
    """
    df = df.copy()

    df["rsi_7"]  = _rsi_calc(df["log_ret"], 7)
    df["rsi_14"] = _rsi_calc(df["log_ret"], 14)
    df["rsi_21"] = _rsi_calc(df["log_ret"], 21)

    df["rsi_overbought"] = (df["rsi_14"] > 70).astype(int)
    df["rsi_oversold"]   = (df["rsi_14"] < 30).astype(int)
    df["rsi_above_50"]   = (df["rsi_14"] > 50).astype(int)
    df["rsi_below_50"]   = (df["rsi_14"] < 50).astype(int)
    df["rsi_dist_50"]    = df["rsi_14"] - 50
    df["rsi_extreme"]    = df["rsi_overbought"] | df["rsi_oversold"]

    return df


# ============================================================================
# GROUP 7 — MACD FEATURES
# ============================================================================

def _add_macd_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 7: MACD line, signal, histogram, and cross signals.

    Uses EMA(12) − EMA(26) on log-returns for scale independence.

    Features:
        macd              — MACD line
        macd_signal       — 9-period EMA of MACD line
        macd_histogram    — MACD line − signal line
        macd_cross_up     — histogram crosses from negative to positive
        macd_cross_down   — histogram crosses from positive to negative
    """
    df = df.copy()
    ret = df["log_ret"]

    ema12 = _ema(ret, 12)
    ema26 = _ema(ret, 26)

    df["macd"]           = ema12 - ema26
    df["macd_signal"]    = _ema(df["macd"], 9)
    df["macd_histogram"] = df["macd"] - df["macd_signal"]

    prev_hist = df["macd_histogram"].shift(1)
    df["macd_cross_up"]   = ((prev_hist < 0) & (df["macd_histogram"] >= 0)).astype(int)
    df["macd_cross_down"] = ((prev_hist > 0) & (df["macd_histogram"] <= 0)).astype(int)

    # Extended MACD aliases (used in lag features)
    df["macd_ret"]        = df["macd"]
    df["macd_ret_signal"] = df["macd_signal"]
    df["macd_ret_hist"]   = df["macd_histogram"]

    return df


# ============================================================================
# GROUP 8 — BOLLINGER BAND FEATURES
# ============================================================================

def _add_bollinger_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 8: Bollinger Bands (20-period, 2σ) and derived features.

    Features:
        bb_upper          — upper band
        bb_middle         — 20-period SMA (middle band)
        bb_lower          — lower band
        bb_width          — (upper − lower) / middle  (bandwidth %)
        distance_to_upper — (upper − close) / atr_14  (normalised)
        distance_to_lower — (close − lower) / atr_14  (normalised)
        touch_upper       — close ≥ bb_upper
        touch_lower       — close ≤ bb_lower
        bb_pct_b          — position within the band (0=lower, 1=upper)
        bb_squeeze        — bandwidth in lowest 20th percentile (bool)
        bb_wide           — bandwidth in highest 80th percentile (bool)
    """
    df    = df.copy()
    close = df["close"]
    atr14 = df["atr_14"]

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std().replace(0, np.nan)

    df["bb_upper"]  = sma20 + 2 * std20
    df["bb_middle"] = sma20
    df["bb_lower"]  = sma20 - 2 * std20
    df["bb_width"]  = (df["bb_upper"] - df["bb_lower"]) / (sma20 + 1e-9) * 100

    df["distance_to_upper"] = (df["bb_upper"] - close) / (atr14 + 1e-9)
    df["distance_to_lower"] = (close - df["bb_lower"]) / (atr14 + 1e-9)

    df["touch_upper"] = (close >= df["bb_upper"]).astype(int)
    df["touch_lower"] = (close <= df["bb_lower"]).astype(int)
    df["bb_pct_b"]    = (close - df["bb_lower"]) / (4 * std20 + 1e-9)

    df["bb_squeeze"] = (df["bb_width"] < df["bb_width"].rolling(20).quantile(0.20)).astype(int)
    df["bb_wide"]    = (df["bb_width"] > df["bb_width"].rolling(20).quantile(0.80)).astype(int)

    # Alias used in volatility section
    df["bb_width_pct"] = df["bb_width"]

    return df


# ============================================================================
# GROUP 9 — STOCHASTIC FEATURES
# ============================================================================

def _add_stochastic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 9: Stochastic oscillator and momentum-reversal signals.

    Features:
        stoch_k           — fast %K (14-period)
        stoch_d           — slow %D (3-period SMA of %K)
        stoch_overbought  — stoch_k > 80
        stoch_oversold    — stoch_k < 20
        stoch_cross_up    — %K crosses above %D from below
        stoch_cross_down  — %K crosses below %D from above
        stoch_kd_diff     — stoch_k − stoch_d
        williams_r        — Williams %R (14-period)
        cci_20            — Commodity Channel Index (20-period)
    """
    df    = df.copy()
    close = df["close"]

    low14  = close.rolling(14).min()
    high14 = close.rolling(14).max()
    rng14  = (high14 - low14).replace(0, np.nan)

    df["stoch_k"]       = 100 * (close - low14) / rng14
    df["stoch_d"]       = df["stoch_k"].rolling(3).mean()
    df["stoch_kd_diff"] = df["stoch_k"] - df["stoch_d"]

    prev_k = df["stoch_k"].shift(1)
    prev_d = df["stoch_d"].shift(1)
    df["stoch_cross_up"]   = ((prev_k <= prev_d) & (df["stoch_k"] > df["stoch_d"])).astype(int)
    df["stoch_cross_down"] = ((prev_k >= prev_d) & (df["stoch_k"] < df["stoch_d"])).astype(int)
    df["stoch_overbought"] = (df["stoch_k"] > 80).astype(int)
    df["stoch_oversold"]   = (df["stoch_k"] < 20).astype(int)
    df["williams_r"]       = -100 * (high14 - close) / rng14

    # CCI
    tp     = (df["high"] + df["low"] + close) / 3
    tp_sma = tp.rolling(20).mean()
    mad    = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    df["cci_20"] = (tp - tp_sma) / (0.015 * mad + 1e-9)

    return df


# ============================================================================
# GROUP 10 — MARKET STRUCTURE FEATURES
# ============================================================================

def _add_structure_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 10: Market structure — Higher Highs/Lows and Lower Highs/Lows.
    Uses a 3-candle pivot to identify local turning points.

    Features:
        higher_high       — current high > previous swing high
        higher_low        — current low  > previous swing low
        lower_high        — current high < previous swing high
        lower_low         — current low  < previous swing low
        bullish_structure — HH AND HL  → uptrend structure
        bearish_structure — LH AND LL  → downtrend structure
        neutral_structure — neither bullish nor bearish
    """
    df   = df.copy()
    high = df["high"]
    low  = df["low"]

    # Rolling max/min of PREVIOUS 5 candles as proxy for "previous swing"
    prev_swing_high = high.shift(1).rolling(5).max()
    prev_swing_low  = low.shift(1).rolling(5).min()

    df["higher_high"] = (high > prev_swing_high).astype(int)
    df["higher_low"]  = (low  > prev_swing_low).astype(int)
    df["lower_high"]  = (high < prev_swing_high).astype(int)
    df["lower_low"]   = (low  < prev_swing_low).astype(int)

    df["bullish_structure"] = (df["higher_high"] & df["higher_low"]).astype(int)
    df["bearish_structure"] = (df["lower_high"]  & df["lower_low"]).astype(int)
    df["neutral_structure"] = (
        ~df["bullish_structure"].astype(bool) &
        ~df["bearish_structure"].astype(bool)
    ).astype(int)

    return df


# ============================================================================
# GROUP 11 — SWING FEATURES
# ============================================================================

def _add_swing_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 11: Local swing high/low turning points (5-bar pivot).

    A swing high is confirmed when the middle bar of a 5-bar window has the
    highest high.  Swing lows are the mirror.

    Features:
        last_swing_high        — price of the most recent confirmed swing high
        last_swing_low         — price of the most recent confirmed swing low
        distance_to_swing_high — (swing_high − close) / atr_14
        distance_to_swing_low  — (close − swing_low)  / atr_14
        bars_since_swing_high  — bars elapsed since last swing high
        bars_since_swing_low   — bars elapsed since last swing low
    """
    df    = df.copy()
    n     = len(df)
    atr   = df["atr_14"].values
    high  = df["high"].values
    low   = df["low"].values
    close = df["close"].values

    last_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)
    bars_sh = np.full(n, n, dtype=float)
    bars_sl = np.full(n, n, dtype=float)

    _sh_price = np.nan
    _sl_price = np.nan
    _sh_bar   = -n
    _sl_bar   = -n

    for i in range(4, n):
        # 5-bar pivot: bar i-2 is the pivot candidate
        pivot = i - 2
        if (high[pivot] >= high[pivot-1] and high[pivot] >= high[pivot-2] and
                high[pivot] >= high[i-1]  and high[pivot] >= high[i]):
            _sh_price = high[pivot]
            _sh_bar   = pivot

        if (low[pivot] <= low[pivot-1] and low[pivot] <= low[pivot-2] and
                low[pivot] <= low[i-1]  and low[pivot] <= low[i]):
            _sl_price = low[pivot]
            _sl_bar   = pivot

        last_sh[i] = _sh_price
        last_sl[i] = _sl_price
        bars_sh[i] = i - _sh_bar if not np.isnan(_sh_price) else n
        bars_sl[i] = i - _sl_bar if not np.isnan(_sl_price) else n

    df["last_swing_high"]        = last_sh
    df["last_swing_low"]         = last_sl
    df["bars_since_swing_high"]  = bars_sh
    df["bars_since_swing_low"]   = bars_sl
    df["distance_to_swing_high"] = (last_sh - close) / (atr + 1e-9)
    df["distance_to_swing_low"]  = (close - last_sl) / (atr + 1e-9)

    return df


# ============================================================================
# GROUP 12 — BREAKOUT FEATURES
# ============================================================================

def _add_breakout_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 12: Structural breakout detection.
    A breakout occurs when close exceeds the rolling N-bar high/low.

    Features:
        break_prev_high   — close > previous candle high
        break_prev_low    — close < previous candle low
        break_5_high      — close > rolling 5-bar high (shifted by 1)
        break_10_high     — close > rolling 10-bar high
        break_20_high     — close > rolling 20-bar high
        break_50_high     — close > rolling 50-bar high
        break_5_low       — close < rolling 5-bar low
        break_10_low      — close < rolling 10-bar low
        break_20_low      — close < rolling 20-bar low
        break_50_low      — close < rolling 50-bar low
    """
    df    = df.copy()
    close = df["close"]
    high  = df["high"]
    low   = df["low"]

    df["break_prev_high"] = (close > high.shift(1)).astype(int)
    df["break_prev_low"]  = (close < low.shift(1)).astype(int)

    for n in (5, 10, 20, 50):
        roll_high = high.shift(1).rolling(n).max()
        roll_low  = low.shift(1).rolling(n).min()
        df[f"break_{n}_high"] = (close > roll_high).astype(int)
        df[f"break_{n}_low"]  = (close < roll_low).astype(int)

    return df


# ============================================================================
# GROUP 13 — LIQUIDITY FEATURES
# ============================================================================

def _add_liquidity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 13: Smart-money liquidity concepts (equal highs/lows,
    double/triple tops/bottoms).

    Two candles are considered 'equal' when their high/low values are within
    0.5 × ATR of each other — a tolerance that adapts to current volatility.

    Features:
        equal_highs          — high ≈ previous high (within 0.5 ATR)
        equal_lows           — low  ≈ previous low  (within 0.5 ATR)
        double_top           — two highs at approximately same level (5-bar)
        double_bottom        — two lows  at approximately same level (5-bar)
        triple_top           — three consecutive equal highs (10-bar)
        triple_bottom        — three consecutive equal lows  (10-bar)
        distance_to_equal_high      — (equal_high_level − close) / atr
        distance_to_equal_low       — (close − equal_low_level)  / atr
        distance_to_double_top      — (double_top_level − close) / atr
        distance_to_double_bottom   — (close − double_bottom_level) / atr
    """
    df   = df.copy()
    tol  = 0.5 * df["atr_14"]
    high = df["high"]
    low  = df["low"]
    atr  = df["atr_14"]

    # Equal highs/lows vs previous candle
    df["equal_highs"] = ((high - high.shift(1)).abs() < tol).astype(int)
    df["equal_lows"]  = ((low  - low.shift(1)).abs()  < tol).astype(int)

    # Double top/bottom: two highs/lows within the last 5 bars are equal
    roll_tol = tol.rolling(5).mean()
    df["double_top"]    = ((high.rolling(5).max() - high.rolling(5).min()) < roll_tol).astype(int)
    df["double_bottom"] = ((low.rolling(5).max()  - low.rolling(5).min())  < roll_tol).astype(int)

    # Triple top/bottom (10-bar window, tighter tolerance)
    roll_tol10 = tol.rolling(10).mean()
    df["triple_top"]    = ((high.rolling(10).max() - high.rolling(10).min()) < 0.7 * roll_tol10).astype(int)
    df["triple_bottom"] = ((low.rolling(10).max()  - low.rolling(10).min())  < 0.7 * roll_tol10).astype(int)

    # Distance features — reference level is rolling max/min
    eq_high_level = high.rolling(5).max()
    eq_low_level  = low.rolling(5).min()
    dt_level      = high.rolling(10).max()
    db_level      = low.rolling(10).min()

    df["distance_to_equal_high"]    = (eq_high_level - df["close"]) / (atr + 1e-9)
    df["distance_to_equal_low"]     = (df["close"] - eq_low_level)  / (atr + 1e-9)
    df["distance_to_double_top"]    = (dt_level - df["close"])      / (atr + 1e-9)
    df["distance_to_double_bottom"] = (df["close"] - db_level)      / (atr + 1e-9)

    return df


# ============================================================================
# GROUP 14 — LIQUIDITY SWEEP FEATURES
# ============================================================================

def _add_liquidity_sweep_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 14: Liquidity sweep / stop-hunt detection (very useful for M1).

    A liquidity sweep happens when price briefly breaks a prior high/low
    (wicking through it) but closes BACK inside — trapping late breakout
    traders.

    Features:
        swept_previous_high — high > prev high AND close < prev high
        swept_previous_low  — low  < prev low  AND close > prev low
        fake_breakout_high  — swept_previous_high with strong bearish body
        fake_breakout_low   — swept_previous_low  with strong bullish body
        stop_hunt_high      — high > 5-bar high AND close below it
        stop_hunt_low       — low  < 5-bar low  AND close above it
    """
    df    = df.copy()
    high  = df["high"]
    low   = df["low"]
    close = df["close"]
    ph    = high.shift(1)   # previous high
    pl    = low.shift(1)    # previous low

    df["swept_previous_high"] = ((high > ph) & (close < ph)).astype(int)
    df["swept_previous_low"]  = ((low  < pl) & (close > pl)).astype(int)

    # Fake breakout requires body confirmation (body_pct from Group 1)
    df["fake_breakout_high"] = (
        (df["swept_previous_high"] == 1) & (df["body_pct"] < -0.3)
    ).astype(int)
    df["fake_breakout_low"] = (
        (df["swept_previous_low"] == 1) & (df["body_pct"] > 0.3)
    ).astype(int)

    # Stop hunt — wick through 5-bar high/low then close back inside
    high5 = high.shift(1).rolling(5).max()
    low5  = low.shift(1).rolling(5).min()
    df["stop_hunt_high"] = ((high > high5) & (close < high5)).astype(int)
    df["stop_hunt_low"]  = ((low  < low5)  & (close > low5)).astype(int)

    return df


# ============================================================================
# GROUP 15 — CONSECUTIVE CANDLE FEATURES
# ============================================================================

def _add_consecutive_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 15: Streak-based candle counts.

    Features:
        consecutive_bull    — current bullish streak length
        consecutive_bear    — current bearish streak length
        candle_streak       — signed streak (+N bullish, -N bearish)
        streak_reversal     — |streak| ≥ 3 (potential reversal setup)
        bull_count_5/10/20  — # bullish candles in last N
        bear_count_5/10/20  — # bearish candles in last N
    """
    df        = df.copy()
    direction = np.sign(df["body_pct"].fillna(0))

    # Compute signed streak with a Python loop (fast enough for row-wise logic)
    streak = [0] * len(df)
    for i in range(1, len(df)):
        d = int(direction.iloc[i])
        p = int(direction.iloc[i - 1])
        streak[i] = (streak[i - 1] + d) if (d == p and d != 0) else d

    df["candle_streak"]    = streak
    df["consecutive_bull"] = df["candle_streak"].clip(lower=0)
    df["consecutive_bear"] = (-df["candle_streak"]).clip(lower=0)
    df["streak_reversal"]  = (df["candle_streak"].abs() >= 3).astype(int)

    bullish = (df["bullish"]).rolling
    for n in (5, 10, 20):
        df[f"bull_count_{n}"] = df["bullish"].rolling(n).sum()
        df[f"bear_count_{n}"] = df["bearish"].rolling(n).sum()

    return df


# ============================================================================
# GROUP 16 — CANDLESTICK PATTERN FEATURES
# ============================================================================

def _add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 16: Classic Japanese candlestick pattern detection (binary 0/1).

    All thresholds are relative to candle range so they work across
    instruments with different pip sizes.

    Features:
        hammer            — small body, large lower wick, tiny upper wick
        inverted_hammer   — small body, large upper wick, tiny lower wick
        hanging_man       — like hammer but after uptrend
        shooting_star     — like inverted_hammer but after uptrend
        doji              — open ≈ close (body < 10% of range)
        bullish_engulfing — bullish body fully engulfs previous bearish body
        bearish_engulfing — bearish body fully engulfs previous bullish body
        morning_star      — 3-bar: big bear, small body, big bull
        evening_star      — 3-bar: big bull, small body, big bear
        inside_bar        — current high/low inside previous high/low
        outside_bar       — current high/low outside previous high/low
        pin_bar           — long wick ≥ 2/3 of range, small body
    """
    df   = df.copy()
    body = df["body_pct"]
    babs = df["body_abs_pct"]
    uwp  = df["upper_wick_pct"]
    lwp  = df["lower_wick_pct"]

    # ── Single-bar patterns ───────────────────────────────────────────────
    df["doji"]            = (babs < 0.10).astype(int)
    df["hammer"]          = ((lwp > 0.50) & (babs < 0.30) & (uwp < 0.10)).astype(int)
    df["inverted_hammer"] = ((uwp > 0.50) & (babs < 0.30) & (lwp < 0.10)).astype(int)

    # Hanging man / shooting star require prior uptrend context (ema5 > ema20)
    uptrend = df["ema5_gt_ema20"]
    df["hanging_man"]   = (df["hammer"]          & uptrend).astype(int)
    df["shooting_star"] = (df["inverted_hammer"] & uptrend).astype(int)

    # Pin bar — large wick (≥ 2×body) on either side
    df["pin_bar"] = (
        ((lwp >= 2 * babs) | (uwp >= 2 * babs)) & (babs < 0.35)
    ).astype(int)

    # ── Two-bar patterns ──────────────────────────────────────────────────
    prev_body = body.shift(1)
    df["bullish_engulfing"] = (
        (body > 0) & (prev_body < 0) & (body.abs() > prev_body.abs())
    ).astype(int)
    df["bearish_engulfing"] = (
        (body < 0) & (prev_body > 0) & (body.abs() > prev_body.abs())
    ).astype(int)

    df["inside_bar"]  = (
        (df["high"] < df["high"].shift(1)) & (df["low"] > df["low"].shift(1))
    ).astype(int)
    df["outside_bar"] = (
        (df["high"] > df["high"].shift(1)) & (df["low"] < df["low"].shift(1))
    ).astype(int)

    # ── Three-bar patterns ────────────────────────────────────────────────
    # Morning Star: big bear → small body → big bull
    b1 = body.shift(2)
    b2 = body.shift(1)
    b3 = body

    df["morning_star"] = (
        (b1 < -0.50) &          # big bearish first
        (b2.abs() < 0.20) &     # small middle body
        (b3 > 0.50)             # big bullish third
    ).astype(int)

    df["evening_star"] = (
        (b1 > 0.50) &
        (b2.abs() < 0.20) &
        (b3 < -0.50)
    ).astype(int)

    return df


# ============================================================================
# GROUP 17 — SESSION FEATURES
# ============================================================================

def _add_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 17: Forex trading session detection (UTC hours).
    Critical for M1 prediction — volatility patterns differ by session.

    Sessions (UTC):
        Tokyo / Asian   00:00 – 09:00
        London          07:00 – 16:00
        New York        12:00 – 21:00
        Overlap         12:00 – 16:00  (London + NY overlap)
        Dead zone       21:00 – 24:00

    Features:
        is_asian_session    — within Asian session hours
        is_london_session   — within London session hours
        is_newyork_session  — within New York session hours
        is_london_open      — first 30 min of London (07:00–07:30)
        is_newyork_open     — first 30 min of NY     (12:00–12:30)
        is_overlap_session  — London + NY overlap
        session_dead        — dead zone (lowest liquidity)
    """
    df = df.copy()
    dt = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    h  = dt.dt.hour
    m  = dt.dt.minute

    df["is_asian_session"]   = ((h >= 0)  & (h < 9)).astype(int)
    df["is_london_session"]  = ((h >= 7)  & (h < 16)).astype(int)
    df["is_newyork_session"] = ((h >= 12) & (h < 21)).astype(int)
    df["is_london_open"]     = ((h == 7)  & (m < 30)).astype(int)
    df["is_newyork_open"]    = ((h == 12) & (m < 30)).astype(int)
    df["is_overlap_session"] = ((h >= 12) & (h < 16)).astype(int)
    df["session_dead"]       = ((h >= 21) | (h < 0)).astype(int)

    return df


# ============================================================================
# GROUP 18 — TIME FEATURES
# ============================================================================

def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 18: Cyclical time encoding — often more predictive than indicators.
    Sine/cosine encoding ensures continuity across period boundaries
    (e.g. hour 23 → hour 0 remains close in embedding space).

    Features:
        hour, minute, day_of_week, week_of_month, month, quarter  (raw)
        hour_sin, hour_cos         — cyclical hour encoding
        min_sin,  min_cos          — cyclical minute encoding
        dow_sin,  dow_cos          — cyclical day-of-week encoding
    """
    df = df.copy()
    dt = pd.to_datetime(df["timestamp"], unit="s", utc=True)

    df["hour"]          = dt.dt.hour
    df["minute"]        = dt.dt.minute
    df["day_of_week"]   = dt.dt.dayofweek
    df["week_of_month"] = (dt.dt.day - 1) // 7 + 1
    df["month"]         = dt.dt.month
    df["quarter"]       = dt.dt.quarter

    # Cyclical (sine/cosine) encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"]        / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"]        / 24)
    df["min_sin"]  = np.sin(2 * np.pi * df["minute"]      / 60)
    df["min_cos"]  = np.cos(2 * np.pi * df["minute"]      / 60)
    df["dow_sin"]  = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df


# ============================================================================
# GROUP 19 — STATISTICAL FEATURES
# ============================================================================

def _add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 19: Rolling statistics on close price and log returns.

    Features:
        rolling_mean_5/10/20   — rolling mean of close (z-score normalised)
        rolling_std_5/10/20    — rolling std of log returns
        rolling_min_20         — rolling 20-bar minimum (normalised)
        rolling_max_20         — rolling 20-bar maximum (normalised)
        ret_mean_3/5/10        — rolling mean of log returns
        ret_std_3/5/10         — rolling std of log returns
    """
    df    = df.copy()
    close = df["close"]
    ret   = df["log_ret"]
    atr   = df["atr_14"]

    # Close rolling stats — normalised by ATR for scale invariance
    for n in (5, 10, 20):
        rm = close.rolling(n).mean()
        rs = close.rolling(n).std().replace(0, np.nan)
        df[f"rolling_mean_{n}"] = (close - rm) / (atr + 1e-9)   # deviation from mean
        df[f"rolling_std_{n}"]  = rs / (atr + 1e-9)

    df["rolling_min_20"] = (close - close.rolling(20).min()) / (atr + 1e-9)
    df["rolling_max_20"] = (close.rolling(20).max() - close) / (atr + 1e-9)

    # Log-return rolling stats
    for n in (3, 5, 10):
        df[f"ret_mean_{n}"] = ret.rolling(n).mean()
        df[f"ret_std_{n}"]  = ret.rolling(n).std()

    return df


# ============================================================================
# GROUP 20 — SUPPORT / RESISTANCE FEATURES
# ============================================================================

def _add_support_resistance_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 20: Dynamic support and resistance levels based on rolling pivots.

    Resistance = rolling 20-bar high (shifted to avoid look-ahead).
    Support    = rolling 20-bar low  (shifted to avoid look-ahead).

    Features:
        nearest_resistance      — rolling 20-bar high level
        nearest_support         — rolling 20-bar low level
        distance_to_resistance  — (resistance − close) / atr_14
        distance_to_support     — (close − support)    / atr_14
        touched_resistance      — high ≥ resistance
        touched_support         — low  ≤ support
    """
    df    = df.copy()
    close = df["close"]
    atr   = df["atr_14"]

    resistance = df["high"].shift(1).rolling(20).max()
    support    = df["low"].shift(1).rolling(20).min()

    df["nearest_resistance"]     = resistance
    df["nearest_support"]        = support
    df["distance_to_resistance"] = (resistance - close) / (atr + 1e-9)
    df["distance_to_support"]    = (close - support)    / (atr + 1e-9)
    df["touched_resistance"]     = (df["high"] >= resistance).astype(int)
    df["touched_support"]        = (df["low"]  <= support).astype(int)

    return df


# ============================================================================
# GROUP 22 — NEWS / CALENDAR FEATURES  (merged by add_calendar_features)
# ============================================================================
# Features added by ecnomic_calandar.calendar_features.add_calendar_features:
#   mins_to_next_high_eur, mins_to_next_high_usd
#   mins_since_last_high_eur, mins_since_last_high_usd
#   mins_to_next_med_eur,  mins_to_next_med_usd
#   in_news_window, post_news_window, high_impact_count_4h
#   news_sentiment, news_score, impact_level,
#   minutes_since_news, major_news_flag, high_impact_news


# ============================================================================
# GROUP 23 — PREDICTION CONFIDENCE PLACEHOLDERS
# ============================================================================

def _add_prediction_confidence_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group 23: Placeholders filled by predict.py after model inference.
    Stored as zeros during training; populated live during prediction.

    Features:
        prediction_probability  — model's raw output probability
        confidence_score        — probability margin past decision threshold
        signal_strength         — composite signal (confidence × streak)
    """
    df = df.copy()
    df["prediction_probability"] = 0.0
    df["confidence_score"]       = 0.0
    df["signal_strength"]        = 0.0
    return df


# ============================================================================
# GROUP 24 — MULTI-TIMEFRAME CONTEXT
# ============================================================================
# Features added by model.htf_features.build_htf_features():
#
# Timeframes: 5m, 10m, 15m, 30m, 1h  (5 timeframes × 22 features = 110 total)
# Prefix per timeframe: tf_label + '_'  e.g. '5m_', '10m_', '15m_', '30m_', '1h_'
#
#   {p}ema20            EMA-20 of HTF close (min_periods=1 — never NaN)
#   {p}ema50            EMA-50 of HTF close (min_periods=1 — never NaN)
#   {p}trend_up         EMA20 > EMA50 flag
#   {p}trend_down       EMA20 < EMA50 flag
#   {p}close_vs_ema20   (close - EMA20) / close  signed %
#   {p}close_vs_ema50   (close - EMA50) / close  signed %
#   {p}rsi14            RSI-14 on HTF log-returns (min_periods=1)
#   {p}rsi_above50      RSI > 50 flag
#   {p}rsi_below50      RSI < 50 flag
#   {p}rsi_ob           RSI > 70 overbought flag
#   {p}rsi_os           RSI < 30 oversold flag
#   {p}rsi_dist50       RSI - 50 continuous signed distance
#   {p}atr14            ATR-14 of HTF candles (min_periods=1)
#   {p}atr_pct          ATR / close * 100
#   {p}range_vs_atr     HTF candle range / ATR
#   {p}body_pct         Signed HTF candle body ratio
#   {p}bullish          HTF close > open flag
#   {p}higher_high      HTF close > 5-bar rolling high
#   {p}lower_low        HTF close < 5-bar rolling low
#   {p}vol_ratio        HTF volume vs 10-bar average
#   {p}fill_ratio       Fraction of expected M1 bars present
#                       (reliability weight — LightGBM learns to use it)


# ============================================================================
# INTERNAL — LAG FEATURES
# ============================================================================

def _add_lag_features(df: pd.DataFrame, lags: tuple = (1, 2, 3, 5, 10)) -> pd.DataFrame:
    """
    Temporal lag copies of key indicator columns.
    Gives the model access to the recent history of each indicator
    without requiring an LSTM (helps tree-based models like LightGBM).

    Columns lagged: log_ret, body_pct, rsi_14, rsi_7, macd_ret_hist,
                    atr_pct, bb_pct_b, stoch_k, stoch_kd_diff,
                    vol_ratio_5_20, cci_20, range_vs_atr
    """
    df = df.copy()
    lag_cols = [
        "log_ret", "body_pct", "rsi_14", "rsi_7",
        "macd_ret_hist", "atr_pct", "bb_pct_b",
        "stoch_k", "stoch_kd_diff", "vol_ratio_5_20",
        "cci_20", "range_vs_atr",
    ]
    for lag in lags:
        for col in lag_cols:
            if col in df.columns:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # Mean-reversion helpers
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

    return df


# ============================================================================
# INTERNAL — GAP BOUNDARIES
# ============================================================================

def _add_gap_boundaries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect gaps in the candle feed (missing bars).
    Rows shortly after a gap have unreliable rolling indicators.

    Features:
        after_gap           — 1 if this candle follows a gap of >3 min
        candles_since_gap   — bars since the last gap (capped at 50)
        in_gap_warmup       — 1 if < 30 bars since a gap (rolling windows unreliable)
    """
    df       = df.copy()
    ts_diff  = df["timestamp"].diff()
    expected = 60   # 1-minute candles

    is_gap = (ts_diff > expected * 3).astype(int)
    df["after_gap"] = is_gap

    since_gap = []
    count = 50
    for g in is_gap:
        count = 0 if g else min(count + 1, 50)
        since_gap.append(count)
    df["candles_since_gap"] = since_gap
    df["in_gap_warmup"]     = (df["candles_since_gap"] < 30).astype(int)

    return df


# ============================================================================
# INTERNAL — INTERACTION TERMS
# ============================================================================

def _add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Multiplicative interaction terms that capture combined signals.
    These often surface non-linear relationships that tree models can use
    as split candidates without needing deep trees.

    Features:
        mom3_x_vol5     — 3-bar momentum × 5-period volatility
        mom5_x_atr      — 5-bar momentum × ATR %
        ret_x_streak    — previous return × candle streak
        rsi_x_streak    — RSI distance from 50 × candle streak
        vol_x_body      — volume ratio × body %
        atr_x_bb        — ATR % × BB position (distance from centre)
    """
    df  = df.copy()
    ret = df["log_ret"]

    mom3 = ret.rolling(3).sum()
    mom5 = ret.rolling(5).sum()

    df["mom3_x_vol5"]  = mom3 * df["vol_5"]
    df["mom5_x_atr"]   = mom5 * df["atr_pct"]
    df["ret_x_streak"] = df.get("prev_ret_signed", ret.shift(1)) * df.get("candle_streak", pd.Series(0, index=df.index)).shift(1).fillna(0)
    df["rsi_x_streak"] = df["rsi_dist_50"] * df.get("candle_streak", pd.Series(0, index=df.index))
    df["vol_x_body"]   = df.get("vol_ratio_5_20", pd.Series(1.0, index=df.index)) * df["body_pct"]
    df["atr_x_bb"]     = df["atr_pct"] * (df["bb_pct_b"] - 0.5)

    # Volume features (OBV)
    vol     = df["volume"].replace(0, np.nan)
    sma5_v  = vol.rolling(5).mean()
    sma20_v = vol.rolling(20).mean()
    df["vol_ratio_5"]  = vol / (sma5_v + 1e-9)
    df["vol_ratio_20"] = vol / (sma20_v + 1e-9)
    df["vol_z20"]      = (vol - sma20_v) / (vol.rolling(20).std() + 1e-9)

    sign = np.sign(df["body_pct"])
    obv  = (sign * vol).cumsum()
    df["obv_slope_5"] = obv.diff(5)
    obv_sma10 = obv.rolling(10).mean()
    obv_std10 = obv.rolling(10).std().replace(0, np.nan)
    df["obv_z10"] = (obv - obv_sma10) / obv_std10

    return df


# ============================================================================
# INTERNAL — TARGET
# ============================================================================

def _add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Binary classification target.
    1 = next candle is GREEN (close > open)
    0 = next candle is RED   (close ≤ open)
    """
    df         = df.copy()
    next_open  = df["open"].shift(-1)
    next_close = df["close"].shift(-1)
    df["target"] = (next_close > next_open).astype(float)
    return df