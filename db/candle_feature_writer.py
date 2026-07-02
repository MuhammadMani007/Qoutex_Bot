"""
db/candle_feature_writer.py
============================
Real-time feature computation for newly inserted live candles.

Called by live_collector.py immediately after each candle is saved to DB.
Loads the last N candles (enough for all rolling windows to warm up),
recomputes ALL features for the last row only, then writes them back
with a single UPDATE WHERE id=?.

KEY FIXES vs original
---------------------
1. NULL sentinel changed from `target IS NULL` to `body_size IS NULL`.
   - target is always NULL for the latest candle (no next candle yet).
   - Using target caused update_null_candles() to loop forever, finding
     the same rows on every call without ever fixing them.
   - body_size is always computable from OHLC data — a NULL body_size
     means the row was genuinely never processed.

2. Zero-range candle ratio NULLs are now 0.0 (set in compute_all_features).
   Zero-range candles (open=high=low=close) produce NaN for body_ratio etc.
   Previously these were stored as NULL, triggering the sentinel every run.
   Now fillna(0.0) in _compute_core_shape ensures they store 0.0.

3. update_null_candles() prints a clear explanation of why target NULLs on
   the latest rows are expected and are NOT a bug.

IMPORTANT: This module imports compute_all_features from the migration
script — do NOT import it at module level in live_collector to avoid
circular imports.  It is imported lazily inside each function.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import pyodbc

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config

WARMUP_LOOKBACK = 350

# NULL sentinel — must match migrate_candle_features.NULL_SENTINEL_COL
# DO NOT use 'target' — it is always NULL for the latest candle by design.
NULL_SENTINEL_COL = "body_size"

_G  = "\033[92m"
_Y  = "\033[93m"
_R  = "\033[91m"
_B  = "\033[94m"
_NC = "\033[0m"


# =============================================================================
# PUBLIC API
# =============================================================================

def update_latest_candle(candle_id: int,
                         symbol: str = None,
                         timeframe: str = None) -> bool:
    """
    Compute and write features for the candle with the given id.

    Loads the last WARMUP_LOOKBACK candles so that all rolling windows
    (EMA-100, ATR-30, BB-20, etc.) are fully warmed up for the last row.
    Only the last row's features are written back to the DB.

    NOTE: The written row will have target=NULL because the "next candle"
    does not exist yet.  This is correct.  The target gets filled the next
    time a candle closes and the previous row's features are recomputed.

    Returns True if written successfully, False on error.
    """
    symbol    = symbol    or config.DISPLAY_SYMBOL
    timeframe = timeframe or config.TIMEFRAME

    t0 = time.perf_counter()

    try:
        df_raw = _load_recent_raw(symbol, timeframe, WARMUP_LOOKBACK)

        if len(df_raw) < 5:
            _warn(f"[feat_writer] Only {len(df_raw)} candles — skipping feature write.")
            return False

        from scripts.migrate_candle_features import compute_all_features, ALL_FEATURE_NAMES
        df_feat = compute_all_features(df_raw)

        if df_feat.empty:
            _warn("[feat_writer] compute_all_features returned empty — skipping.")
            return False

        last_row = df_feat[df_feat["id"] == candle_id]

        if last_row.empty:
            # FIX: If the candle isn't in the window, load a slightly larger
            # window centered on that candle rather than silently skipping.
            _warn(
                f"[feat_writer] candle id={candle_id} not found in last "
                f"{WARMUP_LOOKBACK} rows — trying extended load."
            )
            df_raw2 = _load_raw_around_id(symbol, timeframe, candle_id, WARMUP_LOOKBACK)
            if df_raw2.empty:
                _warn(f"[feat_writer] Extended load also failed for id={candle_id}.")
                return False
            df_feat2  = compute_all_features(df_raw2)
            last_row  = df_feat2[df_feat2["id"] == candle_id]
            if last_row.empty:
                _warn(f"[feat_writer] id={candle_id} still not found after extended load.")
                return False

        _write_one_row(last_row.iloc[0], ALL_FEATURE_NAMES)

        elapsed = (time.perf_counter() - t0) * 1000
        _ok(f"[feat_writer] id={candle_id}  features written  ({elapsed:.0f} ms)")
        return True

    except Exception as exc:
        _warn(f"[feat_writer] Failed for id={candle_id}: {exc}")
        return False


def update_previous_candle_target(symbol: str = None,
                                  timeframe: str = None) -> bool:
    """
    When a new candle closes, the PREVIOUS candle's target columns can now
    be filled (next_candle_up, next_candle_down, next_move_pips, next_return,
    target, prediction_target).

    Call this right after update_latest_candle() to keep target columns
    up to date in real time.

    Returns True if the previous candle's targets were updated, False otherwise.
    """
    symbol    = symbol    or config.DISPLAY_SYMBOL
    timeframe = timeframe or config.TIMEFRAME

    try:
        # Load the last 3 candles — we only need the penultimate one
        df_raw = _load_recent_raw(symbol, timeframe, 3)
        if len(df_raw) < 2:
            return False

        # The second-to-last row is the one whose target we can now fill
        prev_row = df_raw.iloc[-2]
        curr_row = df_raw.iloc[-1]

        next_open  = curr_row["open"]
        next_close = curr_row["close"]
        is_up      = int(next_close > next_open)
        is_down    = int(next_close < next_open)
        pips       = round((next_close - next_open) * 10_000, 2)
        import math
        ret        = round(math.log(next_close / next_open), 8) if next_open > 0 else 0.0

        with _conn() as cn:
            cur = cn.cursor()
            cur.execute(
                """
                UPDATE candles
                SET next_candle_up=?, next_candle_down=?,
                    next_move_pips=?, next_return=?,
                    target=?, prediction_target=?
                WHERE symbol=? AND timeframe=? AND timestamp=?
                """,
                is_up, is_down, pips, ret, is_up, is_up,
                symbol, timeframe, int(prev_row["timestamp"]),
            )
            cn.commit()

        _ok(f"[feat_writer] prev candle target updated → {'UP' if is_up else 'DOWN'}")
        return True

    except Exception as exc:
        _warn(f"[feat_writer] update_previous_candle_target failed: {exc}")
        return False


def update_null_candles(symbol: str = None,
                        timeframe: str = None,
                        batch_size: int = 5_000) -> int:
    """
    Repair all candles that have NULL feature values.

    FIX: Uses body_size IS NULL as the sentinel (not target IS NULL).
    target is always NULL for the latest candle — using it as a sentinel
    caused an infinite loop where the same rows were found and re-queued
    on every call without ever being fixed.

    Returns the number of rows repaired.
    """
    symbol    = symbol    or config.DISPLAY_SYMBOL
    timeframe = timeframe or config.TIMEFRAME

    print(f"\n  {_B}▶{_NC}  [feat_writer] Checking for NULL feature rows "
          f"(sentinel: {NULL_SENTINEL_COL})…")
    print(f"  {_B}│{_NC}  NOTE: target=NULL on the latest candle is EXPECTED "
          f"(no next candle yet) and is not counted.")

    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(
            f"""
            SELECT COUNT(*) FROM candles
            WHERE symbol=? AND timeframe=?
              AND [{NULL_SENTINEL_COL}] IS NULL
            """,
            symbol, timeframe,
        )
        null_count = cur.fetchone()[0]

    if null_count == 0:
        _ok("[feat_writer] No NULL rows found — all features are up to date.")
        _info("(The latest candle may still have target=NULL — that is correct.)")
        return 0

    print(f"  {_Y}⚠{_NC}  [feat_writer] Found {null_count:,} rows with "
          f"NULL {NULL_SENTINEL_COL} — repairing…")

    df_raw = _load_all_raw(symbol, timeframe)
    if df_raw.empty:
        _warn("[feat_writer] No candles found in DB.")
        return 0

    from scripts.migrate_candle_features import compute_all_features, ALL_FEATURE_NAMES
    df_feat = compute_all_features(df_raw)

    if df_feat.empty:
        _warn("[feat_writer] Feature computation returned empty.")
        return 0

    # Re-query so we get the exact IDs (df_feat may have more rows than
    # the NULL set if new candles arrived while we were computing).
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(
            f"""
            SELECT id FROM candles
            WHERE symbol=? AND timeframe=?
              AND [{NULL_SENTINEL_COL}] IS NULL
            ORDER BY timestamp ASC
            """,
            symbol, timeframe,
        )
        null_ids = {r[0] for r in cur.fetchall()}

    df_to_fix = df_feat[df_feat["id"].isin(null_ids)].copy()
    repaired  = _write_batch(df_to_fix, ALL_FEATURE_NAMES, batch_size)

    _ok(f"[feat_writer] Repaired {repaired:,} NULL rows.")
    _info("(target=NULL on the latest candle is still expected — not a bug.)")
    return repaired


# =============================================================================
# INTERNAL HELPERS
# =============================================================================

def _conn():
    return pyodbc.connect(config.get_connection_string(), autocommit=False)


def _load_recent_raw(symbol: str, timeframe: str, n: int) -> pd.DataFrame:
    """Load the most recent n candles, oldest→newest."""
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(
            f"""
            SELECT id, timestamp, [open], high, low, [close], volume
            FROM (
                SELECT TOP ({n}) id, timestamp, [open], high, low, [close], volume
                FROM candles
                WHERE symbol=? AND timeframe=?
                ORDER BY timestamp DESC
            ) sub
            ORDER BY timestamp ASC
            """,
            symbol, timeframe,
        )
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
    return pd.DataFrame.from_records(rows, columns=cols)


def _load_raw_around_id(symbol: str, timeframe: str,
                        candle_id: int, lookback: int) -> pd.DataFrame:
    """
    Load `lookback` candles ending at (and including) candle_id.
    Used as a fallback when the candle wasn't in the standard recent window.
    """
    with _conn() as cn:
        cur = cn.cursor()
        # First get the timestamp of the target candle
        cur.execute(
            "SELECT timestamp FROM candles WHERE id=?", candle_id
        )
        row = cur.fetchone()
        if row is None:
            return pd.DataFrame()
        ts = row[0]

        cur.execute(
            f"""
            SELECT id, timestamp, [open], high, low, [close], volume
            FROM (
                SELECT TOP ({lookback}) id, timestamp, [open], high, low, [close], volume
                FROM candles
                WHERE symbol=? AND timeframe=? AND timestamp <= ?
                ORDER BY timestamp DESC
            ) sub
            ORDER BY timestamp ASC
            """,
            symbol, timeframe, ts,
        )
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
    return pd.DataFrame.from_records(rows, columns=cols)


def _load_all_raw(symbol: str, timeframe: str) -> pd.DataFrame:
    """Load ALL candles, oldest→newest."""
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(
            "SELECT id, timestamp, [open], high, low, [close], volume "
            "FROM candles WHERE symbol=? AND timeframe=? ORDER BY timestamp ASC",
            symbol, timeframe,
        )
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
    return pd.DataFrame.from_records(rows, columns=cols)


def _write_one_row(row: pd.Series, feature_names: list) -> None:
    """Write feature values for a single candle row (UPDATE WHERE id=?)."""
    feature_names_present = [c for c in feature_names if c in row.index]
    set_clause = ", ".join(f"[{c}]=?" for c in feature_names_present)
    sql = f"UPDATE candles SET {set_clause} WHERE id=?"

    vals = []
    for col in feature_names_present:
        v = row.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            vals.append(None)
        elif hasattr(v, "item"):
            vals.append(v.item())
        else:
            vals.append(v)
    vals.append(int(row["id"]))

    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, vals)
        cn.commit()


def _write_batch(df: pd.DataFrame, feature_names: list,
                 batch_size: int) -> int:
    """Write features for multiple rows in batches. Returns rows written."""
    if df.empty:
        return 0

    feature_names_present = [c for c in feature_names if c in df.columns]
    set_clause = ", ".join(f"[{c}]=?" for c in feature_names_present)
    sql = f"UPDATE candles SET {set_clause} WHERE id=?"

    total   = len(df)
    written = 0
    batches = (total + batch_size - 1) // batch_size
    t_start = time.time()

    with _conn() as cn:
        cur = cn.cursor()
        for b in range(batches):
            batch = df.iloc[b * batch_size : (b + 1) * batch_size]
            rows  = []
            for _, row in batch.iterrows():
                vals = []
                for col in feature_names_present:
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
            written += len(batch)

            elapsed   = time.time() - t_start
            rate      = written / elapsed if elapsed > 0 else 1
            remaining = (total - written) / rate
            pct       = written / total * 100
            bar_len   = int(pct / 100 * 25)
            bar       = f"{_G}{'█' * bar_len}{'░' * (25 - bar_len)}{_NC}"
            print(
                f"  {bar}  {pct:5.1f}%  {written:>6,}/{total:,}  "
                f"ETA {remaining:>4.0f}s",
                end="\r",
            )

    print()
    return written


def _ok(msg: str):
    print(f"  {_G}✓{_NC}  {msg}")

def _warn(msg: str):
    print(f"  {_Y}⚠{_NC}  {msg}")

def _info(msg: str):
    print(f"  {_B}│{_NC}  {msg}")