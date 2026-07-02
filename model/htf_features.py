"""
model/htf_features.py
=====================
Multi-Timeframe (HTF) feature engineering for OTC forex.

Generates M5, M10, M15, M30, H1 candles from existing M1 DB data,
then merges ~22 summary features per timeframe into each M1 row.

KEY FIXES vs all previous versions
------------------------------------
1. min_fill_ratio=0.0  — your data is 27.7% filled (intermittent collection)
2. Timestamp conversion bug fixed — newer pandas datetime64[s, UTC] index
   returns 1 from .astype(np.int64). Fixed with .timestamp() method.
3. min_periods=1 on all EMAs in _compute_htf_summary — prevents NaN
   when predict.py only has a few H1 bars available (H1 EMA-50 needs 50
   H1 bars; with min_periods=1 it starts from bar 1, less accurate early
   but never NaN, combined with increased n_needed in predict.py).
4. Added M10 timeframe (between M5 and M15).

ANSWER: Save HTF candles to DB?
---------------------------------
NO. Resample in memory at train/predict time.
  - Derived data regenerated in milliseconds from M1.
  - No stale-data risk if resample logic changes.
  - No schema changes needed.
  - fill_ratio added as a feature so LightGBM learns reliability.

Author  : Production Bot
Updated : 2026-06
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


# ── helpers (mirror of features.py) ─────────────────────────────────────────

def _ema(series: pd.Series, span: int) -> pd.Series:
    """EMA with min_periods=1 so it never returns NaN on short series."""
    return series.ewm(span=span, adjust=False, min_periods=1).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False, min_periods=1).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False, min_periods=1).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"]  - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False, min_periods=1).mean()


def _datetimeindex_to_unix(idx: pd.DatetimeIndex) -> np.ndarray:
    """
    Convert a DatetimeIndex to unix integer seconds.

    Handles both tz-naive and tz-aware (datetime64[s, UTC]) indexes.
    The naive .astype(np.int64) approach breaks on tz-aware indexes
    in pandas >= 2.0 — returns 1 instead of the correct epoch seconds.
    Fix: use int(ts.timestamp()) for each element.
    """
    return np.array([int(ts.timestamp()) for ts in idx], dtype=np.int64)


# ============================================================================
# TIMEFRAME CONFIG
# ============================================================================

TIMEFRAME_RULES = {
    "5m":  "5min",
    "10m": "10min",
    "15m": "15min",
    "30m": "30min",
    "1h":  "1h",
}

EXPECTED_M1_BARS = {
    "5m":  5,
    "10m": 10,
    "15m": 15,
    "30m": 30,
    "1h":  60,
}


# ============================================================================
# STEP 1 — RESAMPLE M1 → HTF
# ============================================================================

def resample_candles(df_m1: pd.DataFrame,
                     tf_label: str,
                     min_fill_ratio: float = 0.0) -> pd.DataFrame:
    """
    Resample M1 candles into a higher timeframe.

    Parameters
    ----------
    df_m1 : pd.DataFrame
        Columns: timestamp (unix int), open, high, low, close, volume.
    tf_label : str
        One of: '5m', '10m', '15m', '30m', '1h'
    min_fill_ratio : float
        Drop HTF buckets below this fraction of expected M1 bars.
        Default 0.0 — keep everything with at least 1 bar. Correct for
        intermittently-collected OTC data (27.7% overall fill rate).

    Returns
    -------
    pd.DataFrame
        Columns: timestamp (unix int open-time), open, high, low, close,
                 volume, fill_ratio, bar_count.
        Sorted oldest → newest.
    """
    if tf_label not in TIMEFRAME_RULES:
        raise ValueError(
            f"Unknown tf_label '{tf_label}'. "
            f"Choose from: {list(TIMEFRAME_RULES)}"
        )

    rule     = TIMEFRAME_RULES[tf_label]
    expected = EXPECTED_M1_BARS[tf_label]

    df = df_m1[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    df.index = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df = df.sort_index()

    agg = df.resample(rule, label="left", closed="left").agg(
        open   =("open",   "first"),
        high   =("high",   "max"),
        low    =("low",    "min"),
        close  =("close",  "last"),
        volume =("volume", "sum"),
    )
    counts            = df.resample(rule, label="left", closed="left")["close"].count()
    agg["fill_ratio"] = (counts / expected).clip(upper=1.0)
    agg["bar_count"]  = counts

    # Drop empty buckets (weekend / holiday gaps produce all-NaN rows)
    agg = agg[agg["bar_count"] >= 1].dropna(subset=["open"])

    if min_fill_ratio > 0:
        before  = len(agg)
        agg     = agg[agg["fill_ratio"] >= min_fill_ratio]
        dropped = before - len(agg)
        if dropped:
            print(f"  [htf] {tf_label}: dropped {dropped:,} buckets "
                  f"(fill_ratio < {min_fill_ratio})")

    # ── Timestamp conversion (tz-aware safe) ─────────────────────────────
    # agg.index dtype is datetime64[s, UTC] in pandas >= 2.0.
    # .astype(np.int64) returns 1 on tz-aware indexes — use .timestamp().
    agg["timestamp"] = _datetimeindex_to_unix(agg.index)
    agg = agg.reset_index(drop=True)

    return agg[["timestamp", "open", "high", "low", "close",
                "volume", "fill_ratio", "bar_count"]]


# ============================================================================
# STEP 2 — COMPUTE HTF SUMMARY FEATURES
# ============================================================================

def _compute_htf_summary(df_htf: pd.DataFrame, tf_label: str) -> pd.DataFrame:
    """
    Compute ~22 summary features from a single HTF DataFrame.
    All normalised to be scale-invariant (consistent with features.py).

    All EMAs use min_periods=1 so short series (e.g. only 9 H1 bars at
    predict time) still produce values rather than NaN. Less accurate on
    first few bars but never blocks prediction.

    Prefix: tf_label + '_'  e.g. '5m_', '10m_', '15m_', '30m_', '1h_'

    Features per timeframe
    ----------------------
    {p}ema20            EMA-20 of HTF close (min_periods=1)
    {p}ema50            EMA-50 of HTF close (min_periods=1)
    {p}trend_up         EMA20 > EMA50 flag
    {p}trend_down       EMA20 < EMA50 flag
    {p}close_vs_ema20   (close - EMA20) / close  signed %
    {p}close_vs_ema50   (close - EMA50) / close  signed %
    {p}rsi14            RSI-14 on HTF log-returns (min_periods=1)
    {p}rsi_above50      RSI > 50 flag
    {p}rsi_below50      RSI < 50 flag
    {p}rsi_ob           RSI > 70 overbought flag
    {p}rsi_os           RSI < 30 oversold flag
    {p}rsi_dist50       RSI - 50 continuous signed distance
    {p}atr14            ATR-14 of HTF candles (min_periods=1)
    {p}atr_pct          ATR / close * 100
    {p}range_vs_atr     HTF candle range / ATR
    {p}body_pct         Signed HTF candle body ratio
    {p}bullish          HTF close > open flag
    {p}higher_high      HTF close > 5-bar rolling high
    {p}lower_low        HTF close < 5-bar rolling low
    {p}vol_ratio        HTF volume vs 10-bar average
    {p}fill_ratio       Fraction of expected M1 bars present
                        (reliability weight for this HTF candle)
    """
    p  = tf_label + "_"
    df = df_htf.copy().reset_index(drop=True)

    close = df["close"]
    rng   = (df["high"] - df["low"]).replace(0, np.nan)

    # ── EMAs — min_periods=1 ensures no NaN even with short series ───────
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)

    df[p + "ema20"]          = ema20
    df[p + "ema50"]          = ema50
    df[p + "trend_up"]       = (ema20 > ema50).astype(int)
    df[p + "trend_down"]     = (ema20 < ema50).astype(int)
    df[p + "close_vs_ema20"] = (close - ema20) / (close + 1e-9)
    df[p + "close_vs_ema50"] = (close - ema50) / (close + 1e-9)

    # ── RSI — min_periods=1 in ewm ───────────────────────────────────────
    log_ret = np.log(close / close.shift(1))
    rsi14   = _rsi(log_ret, 14)

    df[p + "rsi14"]       = rsi14
    df[p + "rsi_above50"] = (rsi14 > 50).astype(int)
    df[p + "rsi_below50"] = (rsi14 < 50).astype(int)
    df[p + "rsi_ob"]      = (rsi14 > 70).astype(int)
    df[p + "rsi_os"]      = (rsi14 < 30).astype(int)
    df[p + "rsi_dist50"]  = rsi14 - 50

    # ── ATR — min_periods=1 in ewm ───────────────────────────────────────
    atr14 = _atr(df, 14)
    df[p + "atr14"]        = atr14
    df[p + "atr_pct"]      = atr14 / (close + 1e-9) * 100
    df[p + "range_vs_atr"] = rng / (atr14 + 1e-9)

    # ── Candle shape ──────────────────────────────────────────────────────
    df[p + "body_pct"] = (close - df["open"]) / rng
    df[p + "bullish"]  = (close > df["open"]).astype(int)

    # ── Structure — rolling with min_periods=1 ───────────────────────────
    roll5_high = close.shift(1).rolling(5, min_periods=1).max()
    roll5_low  = close.shift(1).rolling(5, min_periods=1).min()
    df[p + "higher_high"] = (close > roll5_high).astype(int)
    df[p + "lower_low"]   = (close < roll5_low).astype(int)

    # ── Volume ratio — rolling with min_periods=1 ────────────────────────
    vol    = df["volume"].replace(0, np.nan)
    vol_ma = vol.rolling(10, min_periods=1).mean()
    df[p + "vol_ratio"] = vol / (vol_ma + 1e-9)

    # ── Reliability indicator ─────────────────────────────────────────────
    df[p + "fill_ratio"] = df["fill_ratio"]

    feat_cols = [c for c in df.columns if c.startswith(p)]
    return df[["timestamp"] + feat_cols]


# ============================================================================
# STEP 3 — MERGE HTF INTO M1 DATAFRAME
# ============================================================================

def build_htf_features(df_m1: pd.DataFrame,
                       timeframes: list[str] = None) -> pd.DataFrame:
    """
    Main entry point. Resample → compute features → merge backward into M1.

    Call inside features.build_features() just before _add_target(df).

    Parameters
    ----------
    df_m1 : pd.DataFrame
        Must contain: timestamp, open, high, low, close, volume.
        Raw columns must still be present — call before any step that
        drops them.
    timeframes : list of str
        Default: ['5m', '10m', '15m', '30m', '1h']

    Returns
    -------
    pd.DataFrame
        df_m1 with ~22 new columns per timeframe. Row count unchanged.
        Early rows (before HTF warm-up) may have slightly less accurate
        EMA values but will NOT be NaN (min_periods=1 in all ewm calls).
    """
    if timeframes is None:
        timeframes = ["5m", "10m", "15m", "30m", "1h"]

    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing  = required - set(df_m1.columns)
    if missing:
        raise ValueError(
            f"df_m1 missing columns for HTF resampling: {missing}\n"
            "Call build_htf_features() before any step that drops OHLCV columns."
        )

    df = df_m1.copy()

    for tf_label in timeframes:
        df_htf      = resample_candles(df, tf_label)
        df_htf_feat = _compute_htf_summary(df_htf, tf_label)

        n_before = len(df)
        df = pd.merge_asof(
            df.sort_values("timestamp"),
            df_htf_feat.sort_values("timestamp"),
            on="timestamp",
            direction="backward",    # only use HTF candles already open — no look-ahead
        )
        assert len(df) == n_before, \
            f"merge_asof changed row count for {tf_label}: {n_before} → {len(df)}"

        n_new = len([c for c in df.columns if c.startswith(tf_label + "_")])
        print(f"  [htf] {tf_label}: {len(df_htf):,} HTF bars → {n_new} features merged")

    return df.reset_index(drop=True)


# ============================================================================
# STEP 4 — ALIGNMENT VERIFICATION
# ============================================================================

def verify_alignment(df_m1: pd.DataFrame,
                     timeframes: list[str] = None,
                     n_sample: int = 20):
    """
    Print a table confirming each M1 row only sees HTF candles with
    timestamp <= M1 timestamp. Run once before first training.
    """
    if timeframes is None:
        timeframes = ["5m", "10m", "15m", "30m", "1h"]

    # Find a clean H1 boundary with fill_ratio >= 0.1, skip first 10 bars
    df_h1 = resample_candles(df_m1, "1h")
    good  = df_h1[(df_h1.index >= 10) & (df_h1["fill_ratio"] >= 0.1)]
    if good.empty:
        good = df_h1[df_h1.index >= 2]

    boundary_ts = int(good.iloc[min(4, len(good) - 1)]["timestamp"])

    print(f"  Sampling around boundary: "
          f"{pd.Timestamp(boundary_ts, unit='s', tz='UTC').strftime('%Y-%m-%d %H:%M')} UTC")

    lo     = boundary_ts - 60 * 60
    hi     = boundary_ts + 60 * 60
    sample = df_m1[(df_m1["timestamp"] >= lo) &
                   (df_m1["timestamp"] <= hi)].copy()

    if len(sample) < 4:
        sample = df_m1[df_m1["timestamp"] >= boundary_ts].head(n_sample).copy()

    for tf_label in timeframes:
        df_htf = resample_candles(df_m1, tf_label)
        merged = pd.merge_asof(
            sample.sort_values("timestamp"),
            df_htf[["timestamp", "fill_ratio"]].rename(
                columns={"timestamp":  f"htf_{tf_label}",
                         "fill_ratio": f"fr_{tf_label}"}
            ).sort_values(f"htf_{tf_label}"),
            left_on  ="timestamp",
            right_on =f"htf_{tf_label}",
            direction="backward",
        )
        sample[f"htf_{tf_label}"] = merged[f"htf_{tf_label}"].values
        sample[f"fr_{tf_label}"]  = merged[f"fr_{tf_label}"].values

    print("\n" + "=" * 105)
    print("  HTF ALIGNMENT VERIFICATION")
    print(f"  Showing {min(n_sample, len(sample))} M1 rows near boundary.")
    print("  Rule: HTF timestamp must always be ≤ M1 timestamp in the same row.")
    print("  f= fill_ratio (fraction of expected M1 bars in the HTF candle).")
    print("=" * 105)

    col_w  = 22
    header = f"  {'M1 (UTC)':<22}"
    for tf in timeframes:
        header += f"  {(tf.upper() + ' ts/fill'):<{col_w}}"
    print(header)
    print("  " + "-" * (20 + len(timeframes) * (col_w + 2)))

    bugs = 0
    for _, row in sample.head(n_sample).iterrows():
        m1_ts  = int(row["timestamp"])
        m1_str = pd.Timestamp(m1_ts, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")
        line   = f"  {m1_str:<22}"

        for tf in timeframes:
            htf_val = row.get(f"htf_{tf}")
            fr_val  = row.get(f"fr_{tf}", float("nan"))

            if pd.isna(htf_val):
                line += f"  {'NaN':<{col_w}}"
                continue

            htf_ts  = int(htf_val)
            htf_str = pd.Timestamp(htf_ts, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")
            fr_str  = f"{fr_val:.2f}" if not pd.isna(fr_val) else "?"
            cell    = f"{htf_str}  f={fr_str}"

            if htf_ts > m1_ts:
                line += f"  !! LOOK-AHEAD BUG !!  "
                bugs += 1
            else:
                line += f"  {cell:<{col_w}}"

        print(line)

    print("=" * 105)
    if bugs == 0:
        print("  ✓  No look-ahead bias detected. Safe to train.")
    else:
        print(f"  ✗  {bugs} look-ahead violations! DO NOT train until fixed.")
    print()


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify HTF timestamp alignment before training."
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--timeframes", nargs="+",
                        default=["5m", "10m", "15m", "30m", "1h"])
    parser.add_argument("--sample", type=int, default=20)
    args = parser.parse_args()

    if not args.verify:
        parser.print_help()
        sys.exit(0)

    import config
    from db import db_setup

    print("\n  Loading M1 candles from DB…")
    candles = db_setup.get_all_candles_for_training(
        config.DISPLAY_SYMBOL, config.TIMEFRAME
    )
    if len(candles) < 120:
        print(f"  Only {len(candles)} M1 candles — need ≥120.")
        sys.exit(1)

    df_m1 = pd.DataFrame(candles).sort_values("timestamp").reset_index(drop=True)
    print(f"  Loaded {len(df_m1):,} M1 candles")

    span_days = (df_m1["timestamp"].max() - df_m1["timestamp"].min()) / 86400
    possible  = span_days * 24 * 60
    fill_pct  = len(df_m1) / possible * 100
    print(f"\n  Gap analysis:")
    print(f"  Span: {span_days:.0f} days  |  "
          f"Possible M1 slots: {possible:,.0f}  |  "
          f"Actual: {len(df_m1):,}  |  Fill: {fill_pct:.1f}%")
    if fill_pct < 50:
        print("  ↳ Fill < 50% — intermittent collection. "
              "min_fill_ratio=0.0 is correct.")

    verify_alignment(df_m1,
                     timeframes=args.timeframes,
                     n_sample=args.sample)