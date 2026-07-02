"""
scripts/migrate_candle_features.py
===================================
One-time migration script that:

  STEP 1 — Adds new feature columns to the existing `candles` table
           (all NULL-safe, safe to run multiple times — skips existing cols)

  STEP 2 — Reads all candles from DB into pandas, computes every feature
           in Python (vectorised numpy), then writes back in batches of
           5,000 rows using parameterised UPDATE statements.

  STEP 3 — Adds a separate `candle_features` table (optional, but faster
           for training joins) and populates it from the computed DataFrame.

USAGE
-----
  python scripts/migrate_candle_features.py

  Optional flags:
    --batch   N    update batch size (default 5000)
    --dry-run      compute features but do NOT write to DB (for testing)
    --symbol  SYM  override symbol   (default from config)
    --tf      TF   override timeframe (default from config)
    --force        overwrite ALL rows even already-populated ones
    --fix-nulls    only reprocess rows that still have NULL features

FIX-NULLS SENTINEL LOGIC
-------------------------
  We use `body_size IS NULL` (not `target IS NULL`) as the NULL sentinel.
  Reason: the most recent candles will ALWAYS have `target IS NULL` because
  there is no "next candle" yet — using target as sentinel caused an infinite
  loop where the same ~1700 rows were found and re-queued every run.

  Zero-range candles (open=high=low=close) produce NaN for ratio columns
  (body_ratio, upper_wick_ratio, lower_wick_ratio) because the denominator
  is 0.  These are intentionally stored as 0.0 instead of NULL to avoid
  triggering the fix-nulls loop on every run.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import warnings

import numpy as np
import pandas as pd
import pyodbc

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config

# ── ANSI colours ─────────────────────────────────────────────────────────────
_G  = "\033[92m"
_Y  = "\033[93m"
_R  = "\033[91m"
_B  = "\033[94m"
_W  = "\033[97m"
_NC = "\033[0m"

# ── Batch size for UPDATE statements ─────────────────────────────────────────
DEFAULT_BATCH = 5_000

# ── NULL sentinel column ──────────────────────────────────────────────────────
# We check body_size (always computable, never legitimately NULL) instead of
# target (NULL for the last candle by design) or body_ratio (NULL for zero-
# range candles, which we now store as 0.0 rather than NULL).
NULL_SENTINEL_COL = "body_size"


# =============================================================================
# COLUMN DEFINITIONS
# =============================================================================

# fmt: off
CANDLE_FEATURE_COLS: list[tuple[str, str]] = [
    # ── Core candle shape ────────────────────────────────────────────────
    ("body_size",           "FLOAT"),
    ("candle_range",        "FLOAT"),
    ("upper_wick",          "FLOAT"),
    ("lower_wick",          "FLOAT"),
    ("body_ratio",          "FLOAT"),
    ("upper_wick_ratio",    "FLOAT"),
    ("lower_wick_ratio",    "FLOAT"),

    # ── Returns ──────────────────────────────────────────────────────────
    ("return_1",            "FLOAT"),
    ("return_3",            "FLOAT"),
    ("return_5",            "FLOAT"),
    ("return_10",           "FLOAT"),
    ("return_20",           "FLOAT"),

    # ── Moving averages ───────────────────────────────────────────────────
    ("ema_5",               "FLOAT"),
    ("ema_10",              "FLOAT"),
    ("ema_20",              "FLOAT"),
    ("ema_50",              "FLOAT"),
    ("ema_100",             "FLOAT"),
    ("close_minus_ema5",    "FLOAT"),
    ("close_minus_ema20",   "FLOAT"),
    ("close_minus_ema50",   "FLOAT"),
    ("close_minus_ema100",  "FLOAT"),

    # ── Volatility / ATR ─────────────────────────────────────────────────
    ("atr_5",               "FLOAT"),
    ("atr_14",              "FLOAT"),
    ("atr_30",              "FLOAT"),

    # ── RSI ──────────────────────────────────────────────────────────────
    ("rsi_7",               "FLOAT"),
    ("rsi_14",              "FLOAT"),
    ("rsi_21",              "FLOAT"),

    # ── MACD ─────────────────────────────────────────────────────────────
    ("macd",                "FLOAT"),
    ("macd_signal",         "FLOAT"),
    ("macd_histogram",      "FLOAT"),

    # ── Bollinger Bands ───────────────────────────────────────────────────
    ("bb_upper",            "FLOAT"),
    ("bb_middle",           "FLOAT"),
    ("bb_lower",            "FLOAT"),
    ("bb_width",            "FLOAT"),

    # ── Stochastic ────────────────────────────────────────────────────────
    ("stoch_k",             "FLOAT"),
    ("stoch_d",             "FLOAT"),

    # ── Time ─────────────────────────────────────────────────────────────
    ("hour",                "TINYINT"),
    ("minute",              "TINYINT"),
    ("day_of_week",         "TINYINT"),

    # ── Consecutive candle counts ─────────────────────────────────────────
    ("consecutive_bull",    "SMALLINT"),
    ("consecutive_bear",    "SMALLINT"),
    ("bull_count_5",        "TINYINT"),
    ("bear_count_5",        "TINYINT"),
    ("bull_count_10",       "TINYINT"),
    ("bear_count_10",       "TINYINT"),

    # ── Swing distances ───────────────────────────────────────────────────
    ("distance_to_swing_high", "FLOAT"),
    ("distance_to_swing_low",  "FLOAT"),
    ("bars_since_swing_high",  "SMALLINT"),
    ("bars_since_swing_low",   "SMALLINT"),

    # ── Support / Resistance ──────────────────────────────────────────────
    ("distance_to_support",    "FLOAT"),
    ("distance_to_resistance", "FLOAT"),

    # ── Structure ─────────────────────────────────────────────────────────
    ("higher_high",         "TINYINT"),
    ("higher_low",          "TINYINT"),
    ("lower_high",          "TINYINT"),
    ("lower_low",           "TINYINT"),
    ("bullish_structure",   "TINYINT"),
    ("bearish_structure",   "TINYINT"),
    ("break_prev_high",     "TINYINT"),
    ("break_prev_low",      "TINYINT"),
    ("break_5_high",        "TINYINT"),
    ("break_10_high",       "TINYINT"),
    ("break_20_high",       "TINYINT"),
    ("break_5_low",         "TINYINT"),
    ("break_10_low",        "TINYINT"),
    ("break_20_low",        "TINYINT"),

    # ── Liquidity ─────────────────────────────────────────────────────────
    ("equal_highs",         "TINYINT"),
    ("equal_lows",          "TINYINT"),
    ("double_top",          "TINYINT"),
    ("double_bottom",       "TINYINT"),
    ("triple_top",          "TINYINT"),
    ("triple_bottom",       "TINYINT"),
    ("swept_previous_high", "TINYINT"),
    ("swept_previous_low",  "TINYINT"),
    ("fake_breakout_high",  "TINYINT"),
    ("fake_breakout_low",   "TINYINT"),
    ("stop_hunt_high",      "TINYINT"),
    ("stop_hunt_low",       "TINYINT"),

    # ── Candlestick patterns ───────────────────────────────────────────────
    ("hammer",              "TINYINT"),
    ("inverted_hammer",     "TINYINT"),
    ("shooting_star",       "TINYINT"),
    ("doji",                "TINYINT"),
    ("bullish_engulfing",   "TINYINT"),
    ("bearish_engulfing",   "TINYINT"),
    ("morning_star",        "TINYINT"),
    ("evening_star",        "TINYINT"),
    ("inside_bar",          "TINYINT"),
    ("outside_bar",         "TINYINT"),
    ("pin_bar",             "TINYINT"),

    # ── Sessions ──────────────────────────────────────────────────────────
    ("is_asian_session",    "TINYINT"),
    ("is_london_session",   "TINYINT"),
    ("is_newyork_session",  "TINYINT"),
    ("is_london_open",      "TINYINT"),
    ("is_newyork_open",     "TINYINT"),
    ("is_overlap_session",  "TINYINT"),

    # ── Model targets ─────────────────────────────────────────────────────
    # NOTE: target / next_candle_* will always be NULL for the most recent
    # candle because there is no "next candle" yet.  This is correct and
    # expected — do NOT use these columns as NULL sentinels for fix-nulls.
    ("next_candle_up",      "TINYINT"),
    ("next_candle_down",    "TINYINT"),
    ("next_move_pips",      "FLOAT"),
    ("next_return",         "FLOAT"),
    ("target",              "TINYINT"),
    ("prediction_target",   "TINYINT"),   # alias of target
]
# fmt: on

ALL_FEATURE_NAMES = [c for c, _ in CANDLE_FEATURE_COLS]


# =============================================================================
# DB HELPERS
# =============================================================================

def _conn():
    return pyodbc.connect(config.get_connection_string(), autocommit=False)


def step_1_add_columns(dry_run: bool = False):
    """
    STEP 1: ALTER TABLE candles ADD <col> <type> NULL
    for every feature column that does not already exist.
    Safe to re-run — skips columns that are already present.
    """
    _banner("STEP 1 — Adding columns to candles table")

    if dry_run:
        _warn("DRY RUN — no schema changes will be made")
        for col, dtype in CANDLE_FEATURE_COLS:
            print(f"  {_B}│{_NC}  Would add: {col} {dtype}")
        return

    with _conn() as cn:
        cur = cn.cursor()

        cur.execute("""
            SELECT COLUMN_NAME
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_NAME = 'candles'
        """)
        existing = {r[0].lower() for r in cur.fetchall()}

        added   = 0
        skipped = 0
        for col, dtype in CANDLE_FEATURE_COLS:
            if col.lower() in existing:
                skipped += 1
                continue
            cur.execute(f"ALTER TABLE candles ADD [{col}] {dtype} NULL")
            _ok(f"Added column: {col} ({dtype})")
            added += 1

        cn.commit()

    _ok(f"Schema update done — {added} columns added, {skipped} already existed")


# =============================================================================
# FEATURE COMPUTATION
# =============================================================================

def compute_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a raw OHLCV DataFrame (sorted oldest→newest), compute and return
    a DataFrame with all feature columns + the original 'id' column.

    Input columns required: id, timestamp, open, high, low, close, volume

    KEY CHANGE: Zero-range candles (range == 0) now produce 0.0 for ratio
    columns instead of NaN/NULL.  This prevents fix-nulls from endlessly
    re-queuing them.
    """
    df = df.copy().sort_values("timestamp").reset_index(drop=True)

    _step("Computing features…")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

        df = _compute_core_shape(df)
        df = _compute_returns(df)
        df = _compute_emas(df)
        df = _compute_atr(df)
        df = _compute_rsi(df)
        df = _compute_macd(df)
        df = _compute_bollinger(df)
        df = _compute_stochastic(df)
        df = _compute_time(df)
        df = _compute_consecutive(df)
        df = _compute_swings(df)
        df = _compute_support_resistance(df)
        df = _compute_structure(df)
        df = _compute_liquidity(df)
        df = _compute_patterns(df)
        df = _compute_sessions(df)
        df = _compute_targets(df)

    df = df.copy()

    _ok(f"Features computed — {len(df):,} rows × {len(ALL_FEATURE_NAMES)} feature columns")
    return df


# ── Core candle shape ─────────────────────────────────────────────────────────

def _compute_core_shape(df: pd.DataFrame) -> pd.DataFrame:
    rng = df["high"] - df["low"]          # raw range, may be 0
    rng_safe = rng.replace(0, np.nan)     # NaN only for division — not stored

    df["body_size"]    = (df["close"] - df["open"]).abs()
    df["candle_range"] = rng
    df["upper_wick"]   = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"]   = df[["open", "close"]].min(axis=1) - df["low"]

    # FIX: fillna(0) so zero-range candles store 0.0 not NULL.
    # A doji with range=0 has body_ratio=0 (no body relative to no range).
    df["body_ratio"]       = (df["body_size"]  / rng_safe).fillna(0.0).round(6)
    df["upper_wick_ratio"] = (df["upper_wick"] / rng_safe).fillna(0.0).round(6)
    df["lower_wick_ratio"] = (df["lower_wick"] / rng_safe).fillna(0.0).round(6)

    # Internal helpers
    df["_rng"]      = rng_safe
    df["_body_pct"] = ((df["close"] - df["open"]) / rng_safe).fillna(0.0)
    df["_babs"]     = df["_body_pct"].abs()
    df["_uwp"]      = (df["upper_wick"] / rng_safe).fillna(0.0)
    df["_lwp"]      = (df["lower_wick"] / rng_safe).fillna(0.0)

    return df


# ── Returns ───────────────────────────────────────────────────────────────────

def _compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    for n in (1, 3, 5, 10, 20):
        df[f"return_{n}"] = np.log(df["close"] / df["close"].shift(n)).round(8)
    return df


# ── EMAs ─────────────────────────────────────────────────────────────────────

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def _compute_emas(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    for p in (5, 10, 20, 50, 100):
        df[f"ema_{p}"] = _ema(close, p).round(6)

    for p in (5, 20, 50, 100):
        df[f"close_minus_ema{p}"] = (close - df[f"ema_{p}"]).round(6)

    return df


# ── ATR ───────────────────────────────────────────────────────────────────────

def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"]  - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()

def _compute_atr(df: pd.DataFrame) -> pd.DataFrame:
    df["atr_5"]  = _atr(df, 5).round(6)
    df["atr_14"] = _atr(df, 14).round(6)
    df["atr_30"] = _atr(df, 30).round(6)
    df["_atr14"] = df["atr_14"]
    return df


# ── RSI ───────────────────────────────────────────────────────────────────────

def _rsi(s: pd.Series, period: int) -> pd.Series:
    delta = s.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).round(4)

def _compute_rsi(df: pd.DataFrame) -> pd.DataFrame:
    log_ret = np.log(df["close"] / df["close"].shift(1))
    df["rsi_7"]  = _rsi(log_ret, 7)
    df["rsi_14"] = _rsi(log_ret, 14)
    df["rsi_21"] = _rsi(log_ret, 21)
    return df


# ── MACD ─────────────────────────────────────────────────────────────────────

def _compute_macd(df: pd.DataFrame) -> pd.DataFrame:
    log_ret = np.log(df["close"] / df["close"].shift(1))
    ema12   = _ema(log_ret, 12)
    ema26   = _ema(log_ret, 26)

    df["macd"]           = (ema12 - ema26).round(8)
    df["macd_signal"]    = _ema(df["macd"], 9).round(8)
    df["macd_histogram"] = (df["macd"] - df["macd_signal"]).round(8)
    return df


# ── Bollinger Bands ───────────────────────────────────────────────────────────

def _compute_bollinger(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std().replace(0, np.nan)

    df["bb_upper"]  = (sma20 + 2 * std20).round(6)
    df["bb_middle"] = sma20.round(6)
    df["bb_lower"]  = (sma20 - 2 * std20).round(6)
    df["bb_width"]  = ((df["bb_upper"] - df["bb_lower"]) / (sma20 + 1e-9) * 100).round(4)
    return df


# ── Stochastic ────────────────────────────────────────────────────────────────

def _compute_stochastic(df: pd.DataFrame) -> pd.DataFrame:
    close  = df["close"]
    low14  = close.rolling(14).min()
    high14 = close.rolling(14).max()
    rng14  = (high14 - low14).replace(0, np.nan)

    df["stoch_k"] = (100 * (close - low14) / rng14).round(4)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean().round(4)
    return df


# ── Time ─────────────────────────────────────────────────────────────────────

def _compute_time(df: pd.DataFrame) -> pd.DataFrame:
    dt = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["hour"]        = dt.dt.hour.fillna(0).astype("int8")
    df["minute"]      = dt.dt.minute.fillna(0).astype("int8")
    df["day_of_week"] = dt.dt.dayofweek.fillna(0).astype("int8")
    return df


# ── Consecutive candle counts ─────────────────────────────────────────────────

def _compute_consecutive(df: pd.DataFrame) -> pd.DataFrame:
    body_pct  = df["_body_pct"].fillna(0)
    direction = np.sign(body_pct)

    streak = [0] * len(df)
    for i in range(1, len(df)):
        d = int(direction.iloc[i])
        p = int(direction.iloc[i - 1])
        streak[i] = (streak[i - 1] + d) if (d == p and d != 0) else d

    streak_s = pd.Series(streak, index=df.index)
    df["consecutive_bull"] = streak_s.clip(lower=0).astype("int16")
    df["consecutive_bear"] = (-streak_s).clip(lower=0).astype("int16")

    bullish = (df["close"] > df["open"]).astype(int)
    bearish = (df["close"] < df["open"]).astype(int)

    df["bull_count_5"]  = bullish.rolling(5,  min_periods=1).sum().fillna(0).astype("int8")
    df["bear_count_5"]  = bearish.rolling(5,  min_periods=1).sum().fillna(0).astype("int8")
    df["bull_count_10"] = bullish.rolling(10, min_periods=1).sum().fillna(0).astype("int8")
    df["bear_count_10"] = bearish.rolling(10, min_periods=1).sum().fillna(0).astype("int8")

    df["_streak"] = streak_s
    return df


# ── Swing high/low (5-bar pivot) ─────────────────────────────────────────────

def _compute_swings(df: pd.DataFrame) -> pd.DataFrame:
    n     = len(df)
    atr   = df["_atr14"].values
    high  = df["high"].values
    low   = df["low"].values
    close = df["close"].values

    last_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)
    bars_sh = np.full(n, n, dtype=float)
    bars_sl = np.full(n, n, dtype=float)

    _sh_price = np.nan;  _sh_bar = -n
    _sl_price = np.nan;  _sl_bar = -n

    for i in range(4, n):
        p = i - 2
        if (high[p] >= high[p-1] and high[p] >= high[p-2] and
                high[p] >= high[i-1]  and high[p] >= high[i]):
            _sh_price = high[p];  _sh_bar = p

        if (low[p] <= low[p-1] and low[p] <= low[p-2] and
                low[p] <= low[i-1]  and low[p] <= low[i]):
            _sl_price = low[p];  _sl_bar = p

        last_sh[i] = _sh_price
        last_sl[i] = _sl_price
        bars_sh[i] = i - _sh_bar if not np.isnan(_sh_price) else n
        bars_sl[i] = i - _sl_bar if not np.isnan(_sl_price) else n

    df["distance_to_swing_high"] = ((last_sh - close) / (atr + 1e-9)).round(4)
    df["distance_to_swing_low"]  = ((close - last_sl) / (atr + 1e-9)).round(4)
    df["bars_since_swing_high"]  = np.clip(bars_sh, 0, 32767).astype(float)
    df["bars_since_swing_low"]   = np.clip(bars_sl, 0, 32767).astype(float)
    return df


# ── Support / Resistance ──────────────────────────────────────────────────────

def _compute_support_resistance(df: pd.DataFrame) -> pd.DataFrame:
    atr        = df["_atr14"]
    resistance = df["high"].shift(1).rolling(20).max()
    support    = df["low"].shift(1).rolling(20).min()

    df["distance_to_resistance"] = ((resistance - df["close"]) / (atr + 1e-9)).round(4)
    df["distance_to_support"]    = ((df["close"] - support)    / (atr + 1e-9)).round(4)
    return df


# ── Structure features ────────────────────────────────────────────────────────

def _compute_structure(df: pd.DataFrame) -> pd.DataFrame:
    high  = df["high"]
    low   = df["low"]
    close = df["close"]

    prev_sh = high.shift(1).rolling(5).max()
    prev_sl = low.shift(1).rolling(5).min()

    df["higher_high"] = (high > prev_sh).fillna(False).astype("int8")
    df["higher_low"]  = (low  > prev_sl).fillna(False).astype("int8")
    df["lower_high"]  = (high < prev_sh).fillna(False).astype("int8")
    df["lower_low"]   = (low  < prev_sl).fillna(False).astype("int8")

    df["bullish_structure"] = (df["higher_high"] & df["higher_low"]).astype("int8")
    df["bearish_structure"] = (df["lower_high"]  & df["lower_low"]).astype("int8")

    df["break_prev_high"] = (close > high.shift(1)).fillna(False).astype("int8")
    df["break_prev_low"]  = (close < low.shift(1)).fillna(False).astype("int8")

    for n in (5, 10, 20):
        rh = high.shift(1).rolling(n).max()
        rl = low.shift(1).rolling(n).min()
        df[f"break_{n}_high"] = (close > rh).fillna(False).astype("int8")
        df[f"break_{n}_low"]  = (close < rl).fillna(False).astype("int8")

    return df


# ── Liquidity features ────────────────────────────────────────────────────────

def _compute_liquidity(df: pd.DataFrame) -> pd.DataFrame:
    high  = df["high"]
    low   = df["low"]
    close = df["close"]
    atr   = df["_atr14"]
    tol   = 0.5 * atr

    df["equal_highs"] = ((high - high.shift(1)).abs() < tol).fillna(False).astype("int8")
    df["equal_lows"]  = ((low  - low.shift(1)).abs()  < tol).fillna(False).astype("int8")

    rt5 = tol.rolling(5).mean()
    df["double_top"]    = ((high.rolling(5).max() - high.rolling(5).min()) < rt5).fillna(False).astype("int8")
    df["double_bottom"] = ((low.rolling(5).max()  - low.rolling(5).min())  < rt5).fillna(False).astype("int8")

    rt10 = tol.rolling(10).mean()
    df["triple_top"]    = ((high.rolling(10).max() - high.rolling(10).min()) < 0.7 * rt10).fillna(False).astype("int8")
    df["triple_bottom"] = ((low.rolling(10).max()  - low.rolling(10).min())  < 0.7 * rt10).fillna(False).astype("int8")

    ph = high.shift(1)
    pl = low.shift(1)
    df["swept_previous_high"] = ((high > ph) & (close < ph)).fillna(False).astype("int8")
    df["swept_previous_low"]  = ((low  < pl) & (close > pl)).fillna(False).astype("int8")

    body = df["_body_pct"]
    df["fake_breakout_high"] = ((df["swept_previous_high"] == 1) & (body < -0.3)).fillna(False).astype("int8")
    df["fake_breakout_low"]  = ((df["swept_previous_low"]  == 1) & (body >  0.3)).fillna(False).astype("int8")

    high5 = high.shift(1).rolling(5).max()
    low5  = low.shift(1).rolling(5).min()
    df["stop_hunt_high"] = ((high > high5) & (close < high5)).fillna(False).astype("int8")
    df["stop_hunt_low"]  = ((low  < low5)  & (close > low5)).fillna(False).astype("int8")

    return df


# ── Candlestick patterns ──────────────────────────────────────────────────────

def _compute_patterns(df: pd.DataFrame) -> pd.DataFrame:
    babs = df["_babs"]
    uwp  = df["_uwp"]
    lwp  = df["_lwp"]
    body = df["_body_pct"]

    df["doji"]            = (babs < 0.10).fillna(False).astype("int8")
    df["hammer"]          = ((lwp > 0.50) & (babs < 0.30) & (uwp < 0.10)).fillna(False).astype("int8")
    df["inverted_hammer"] = ((uwp > 0.50) & (babs < 0.30) & (lwp < 0.10)).fillna(False).astype("int8")

    uptrend = (df["ema_5"] > df["ema_20"]).fillna(False).astype(int)
    df["shooting_star"]  = (df["inverted_hammer"] & uptrend).astype("int8")

    df["pin_bar"] = (
        ((lwp >= 2 * babs) | (uwp >= 2 * babs)) & (babs < 0.35)
    ).fillna(False).astype("int8")

    prev_body = body.shift(1)
    df["bullish_engulfing"] = (
        (body > 0) & (prev_body < 0) & (body.abs() > prev_body.abs())
    ).fillna(False).astype("int8")
    df["bearish_engulfing"] = (
        (body < 0) & (prev_body > 0) & (body.abs() > prev_body.abs())
    ).fillna(False).astype("int8")

    df["inside_bar"]  = (
        (df["high"] < df["high"].shift(1)) & (df["low"] > df["low"].shift(1))
    ).fillna(False).astype("int8")
    df["outside_bar"] = (
        (df["high"] > df["high"].shift(1)) & (df["low"] < df["low"].shift(1))
    ).fillna(False).astype("int8")

    b1, b2, b3 = body.shift(2), body.shift(1), body
    df["morning_star"] = ((b1 < -0.50) & (b2.abs() < 0.20) & (b3 > 0.50)).fillna(False).astype("int8")
    df["evening_star"] = ((b1 >  0.50) & (b2.abs() < 0.20) & (b3 < -0.50)).fillna(False).astype("int8")

    return df


# ── Session features ──────────────────────────────────────────────────────────

def _compute_sessions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    h = df["hour"]
    m = df["minute"]

    df["is_asian_session"]   = ((h >= 0)  & (h < 9)).fillna(False).astype("int8")
    df["is_london_session"]  = ((h >= 7)  & (h < 16)).fillna(False).astype("int8")
    df["is_newyork_session"] = ((h >= 12) & (h < 21)).fillna(False).astype("int8")
    df["is_london_open"]     = ((h == 7)  & (m < 30)).fillna(False).astype("int8")
    df["is_newyork_open"]    = ((h == 12) & (m < 30)).fillna(False).astype("int8")
    df["is_overlap_session"] = ((h >= 12) & (h < 16)).fillna(False).astype("int8")
    return df


# ── Model targets ─────────────────────────────────────────────────────────────

def _compute_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute next-candle target columns.

    IMPORTANT: The very last row will always have NULL targets because
    there is no next candle yet.  This is correct and expected behaviour.
    Do NOT use target / next_candle_* as NULL sentinels in fix-nulls logic.
    """
    df = df.copy()
    next_open  = df["open"].shift(-1)
    next_close = df["close"].shift(-1)

    df["next_candle_up"]    = (next_close > next_open).astype(float).where(next_close.notna(), other=np.nan)
    df["next_candle_down"]  = (next_close < next_open).astype(float).where(next_close.notna(), other=np.nan)
    df["next_move_pips"]    = ((next_close - next_open) * 10_000).round(2)
    df["next_return"]       = np.log(next_close / next_open).round(8)
    df["target"]            = df["next_candle_up"]
    df["prediction_target"] = df["next_candle_up"]
    return df


# =============================================================================
# STEP 2 — WRITE FEATURES BACK TO DB
# =============================================================================

def step_2_populate(df: pd.DataFrame, batch_size: int = DEFAULT_BATCH,
                    dry_run: bool = False, force: bool = False):
    """
    STEP 2: UPDATE candles SET col1=?, col2=?, … WHERE id=?

    FIX: In normal (non-force) mode, we now skip rows where body_size IS NOT
    NULL rather than target IS NOT NULL.  body_size is always computable so
    it reliably indicates whether a row has been populated.  Using target
    caused an infinite fix-nulls loop because the latest candles always have
    target=NULL (no next candle exists yet).
    """
    _banner("STEP 2 — Writing features to candles table")

    if dry_run:
        _warn("DRY RUN — no DB writes will be performed")
        _info(f"Would update {len(df):,} rows × {len(ALL_FEATURE_NAMES)} columns")
        return

    if not force:
        with _conn() as cn:
            cur = cn.cursor()
            # FIX: use body_size as sentinel, not target
            cur.execute(
                f"SELECT id FROM candles "
                f"WHERE symbol=? AND timeframe=? AND [{NULL_SENTINEL_COL}] IS NOT NULL",
                config.DISPLAY_SYMBOL, config.TIMEFRAME
            )
            already_done = {r[0] for r in cur.fetchall()}

        if already_done:
            _info(
                f"Skipping {len(already_done):,} rows already populated "
                f"(use --force to overwrite)"
            )
            df = df[~df["id"].isin(already_done)].copy()

    if df.empty:
        _ok("Nothing to update — all rows already populated.")
        return

    _info(f"Rows to update: {len(df):,}")

    feature_names_in_df = [c for c in ALL_FEATURE_NAMES if c in df.columns]
    set_clause = ", ".join(f"[{c}]=?" for c in feature_names_in_df)
    sql = f"UPDATE candles SET {set_clause} WHERE id=?"

    total     = len(df)
    batches   = (total + batch_size - 1) // batch_size
    updated   = 0
    t_start   = time.time()

    with _conn() as cn:
        cur = cn.cursor()

        for b in range(batches):
            batch = df.iloc[b * batch_size : (b + 1) * batch_size]

            rows = []
            for _, row in batch.iterrows():
                vals = []
                for col in feature_names_in_df:
                    v = row.get(col)
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        vals.append(None)
                    elif hasattr(v, "item"):
                        vals.append(v.item())
                    else:
                        vals.append(v)
                vals.append(int(row["id"]))
                rows.append(vals)

            cur.executemany(sql, rows)
            cn.commit()

            updated   += len(batch)
            elapsed    = time.time() - t_start
            rate       = updated / elapsed if elapsed > 0 else 0
            remaining  = (total - updated) / rate if rate > 0 else 0
            pct        = updated / total * 100
            bar_len    = int(pct / 100 * 30)
            bar        = f"{_G}{'█' * bar_len}{'░' * (30 - bar_len)}{_NC}"

            print(
                f"  {bar}  {pct:5.1f}%  "
                f"{updated:>7,}/{total:,}  "
                f"{rate:>6.0f} rows/s  "
                f"ETA {remaining:>5.0f}s",
                end="\r",
            )

    print()
    elapsed = time.time() - t_start
    _ok(
        f"Update complete — {updated:,} rows in {elapsed:.1f}s "
        f"({updated / elapsed:.0f} rows/s)"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Migrate / repair candle features in the candles table."
    )
    parser.add_argument("--batch",      type=int, default=DEFAULT_BATCH)
    parser.add_argument("--dry-run",    action="store_true")
    parser.add_argument("--force",      action="store_true",
                        help="Overwrite ALL rows, even already-populated ones")
    parser.add_argument("--fix-nulls",  action="store_true",
                        help="Only reprocess rows that still have NULL features. "
                             "Uses body_size as sentinel (NOT target — target is "
                             "always NULL for the latest candle by design).")
    parser.add_argument("--symbol",     default=config.DISPLAY_SYMBOL)
    parser.add_argument("--tf",         default=config.TIMEFRAME)
    args = parser.parse_args()

    _banner("CANDLE FEATURE MIGRATION")
    _info(f"Symbol    : {args.symbol}")
    _info(f"Timeframe : {args.tf}")
    _info(f"Batch     : {args.batch:,}")
    _info(f"Mode      : {'DRY RUN' if args.dry_run else 'FIX NULLS' if args.fix_nulls else 'FORCE ALL' if args.force else 'NORMAL (skip populated)'}")
    _info(f"Sentinel  : {NULL_SENTINEL_COL} IS NULL  (not target — see fix-nulls note)")

    step_1_add_columns(dry_run=args.dry_run)

    _step("Loading all candles from DB…")
    t0 = time.time()
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(
            "SELECT id, timestamp, [open], high, low, [close], volume "
            "FROM candles WHERE symbol=? AND timeframe=? ORDER BY timestamp ASC",
            args.symbol, args.tf,
        )
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]

    df_raw = pd.DataFrame.from_records(rows, columns=cols)
    _ok(f"Loaded {len(df_raw):,} candles in {time.time() - t0:.1f}s")

    if df_raw.empty:
        _warn("No candles found — nothing to do.")
        return

    _step("Computing features for all rows…")
    df_feat = compute_all_features(df_raw)

    if args.fix_nulls and not args.force:
        _step(f"Finding rows with NULL {NULL_SENTINEL_COL} in DB…")
        _info("(target NULLs on latest candles are EXPECTED and are NOT repaired)")
        with _conn() as cn:
            cur = cn.cursor()
            cur.execute(
                f"""
                SELECT id FROM candles
                WHERE symbol=? AND timeframe=?
                  AND [{NULL_SENTINEL_COL}] IS NULL
                ORDER BY timestamp ASC
                """,
                args.symbol, args.tf,
            )
            null_ids = {r[0] for r in cur.fetchall()}

        _info(f"Rows with NULL {NULL_SENTINEL_COL} : {len(null_ids):,}")

        if not null_ids:
            _ok("No NULL rows found — everything is already populated.")
            _info("(The latest candle(s) will still have target=NULL — this is correct.)")
            return

        df_to_write = df_feat[df_feat["id"].isin(null_ids)].copy()
        _info(f"Rows to rewrite : {len(df_to_write):,}")

    else:
        df_to_write = df_feat

    step_2_populate(
        df_to_write,
        batch_size = args.batch,
        dry_run    = args.dry_run,
        force      = args.force or args.fix_nulls,
    )

    _banner("MIGRATION COMPLETE")
    _info("Your candles table now contains pre-computed features.")
    if args.fix_nulls:
        _info(f"Sentinel used : {NULL_SENTINEL_COL} IS NULL")
        _info("NOTE: target/next_candle_* will remain NULL for the latest candle")
        _info("      — this is CORRECT (no next candle exists yet).")
    _info("")
    _info("TIP: Run with --fix-nulls after the bot collects new live candles.")


# =============================================================================
# TERMINAL HELPERS
# =============================================================================

def _banner(msg: str):
    print(f"\n  {_W}{'═' * 58}{_NC}")
    print(f"  {_W}  {msg}{_NC}")
    print(f"  {_W}{'═' * 58}{_NC}\n")

def _step(msg: str):
    print(f"\n  {_B}▶  {msg}{_NC}")

def _info(msg: str):
    print(f"  {_B}│{_NC}  {msg}")

def _ok(msg: str):
    print(f"  {_G}✓{_NC}  {msg}")

def _warn(msg: str):
    print(f"  {_Y}⚠{_NC}  {msg}")


if __name__ == "__main__":
    main()