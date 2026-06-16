"""
calendar/calendar_features.py
Reads economic calendar events from an EXTERNAL DB (your other project)
and adds calendar features to the feature matrix.

NO scraping happens here.  The news_events table is read-only from this
project's perspective.  The external DB is configured via:
    config.NEWS_DB_CONNECTION_STRING  (points to your other project's DB)

Features added per candle
--------------------------
  mins_to_next_high_eur    minutes until next High-impact EUR event  (capped 480)
  mins_to_next_high_usd    minutes until next High-impact USD event  (capped 480)
  mins_since_last_high_eur minutes since last High-impact EUR event  (capped 480)
  mins_since_last_high_usd minutes since last High-impact USD event  (capped 480)
  mins_to_next_med_eur     minutes until next Medium-impact EUR event (capped 480)
  mins_to_next_med_usd     minutes until next Medium-impact USD event (capped 480)
  in_news_window           1 if within 30 mins of ANY High-impact EUR/USD event
  post_news_window         1 if within 60 mins AFTER a High-impact EUR/USD event
  high_impact_count_4h     count of High-impact EUR/USD events in next 4 hours
"""

from __future__ import annotations

import os
import sys
import logging
import numpy as np
import pandas as pd
import pyodbc

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config

log = logging.getLogger(__name__)

CAP_MINS = 480   # cap lookahead / lookback at 8 hours

# Cache so we don't re-query the external DB on every feature build call
_events_cache: pd.DataFrame | None = None


# ---------------------------------------------------------------------------
# Load events from EXTERNAL news DB (read-only)
# ---------------------------------------------------------------------------

def _load_events(force_reload: bool = False) -> pd.DataFrame:
    """
    Load EUR/USD High + Medium impact events from the external news DB.
    Results are cached in memory for the lifetime of the process.
    Pass force_reload=True to refresh (e.g. after a calendar sync in the
    other project has inserted new rows).
    """
    global _events_cache
    if _events_cache is not None and not force_reload:
        return _events_cache

    try:
        conn_str = config.NEWS_DB_CONNECTION_STRING
        with pyodbc.connect(conn_str) as cn:
            cur = cn.cursor()
            cur.execute("""
                SELECT event_ts, currency, impact, title
                FROM news_events
                WHERE currency IN ('EUR', 'USD')
                  AND impact   IN ('High', 'Medium')
                ORDER BY event_ts ASC
            """)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]

        df = pd.DataFrame.from_records(rows, columns=cols)
        _events_cache = df
        log.info("[calendar] Loaded %d news events from external DB (%s).",
                 len(df), config.NEWS_DB_NAME)
        return df

    except Exception as exc:
        log.warning(
            "[calendar] Could not load news events from external DB "
            "(%s on %s): %s  —  calendar features will be zeroed out.",
            config.NEWS_DB_NAME, config.NEWS_DB_SERVER, exc
        )
        empty = pd.DataFrame(columns=["event_ts", "currency", "impact", "title"])
        _events_cache = empty
        return empty


def clear_events_cache() -> None:
    """Force a fresh DB read on the next feature build call."""
    global _events_cache
    _events_cache = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def add_calendar_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a feature DataFrame with 'timestamp' as a column (unix seconds),
    add calendar-based columns and return the enriched DataFrame.

    Safe to call even if the external DB is unreachable — in that case all
    calendar columns are set to CAP_MINS / 0 so training continues without
    crashing.

    The DataFrame's index is NOT modified; timestamp is read as a column.
    """
    events = _load_events()

    # Support both timestamp-as-column and timestamp-as-index
    if "timestamp" in feat_df.columns:
        candle_ts = np.array(feat_df["timestamp"], dtype=np.int64)
    else:
        candle_ts = np.array(feat_df.index, dtype=np.int64)

    # Split by currency + impact
    high_eur = _ts_array(events, "EUR", "High")
    high_usd = _ts_array(events, "USD", "High")
    med_eur  = _ts_array(events, "EUR", "Medium")
    med_usd  = _ts_array(events, "USD", "Medium")
    all_high = np.sort(np.concatenate([high_eur, high_usd])) if (len(high_eur) + len(high_usd)) > 0 else np.array([], dtype=np.int64)

    df = feat_df.copy()

    df["mins_to_next_high_eur"]    = _mins_to_next(candle_ts,   high_eur)
    df["mins_to_next_high_usd"]    = _mins_to_next(candle_ts,   high_usd)
    df["mins_since_last_high_eur"] = _mins_since_last(candle_ts, high_eur)
    df["mins_since_last_high_usd"] = _mins_since_last(candle_ts, high_usd)
    df["mins_to_next_med_eur"]     = _mins_to_next(candle_ts,   med_eur)
    df["mins_to_next_med_usd"]     = _mins_to_next(candle_ts,   med_usd)

    df["in_news_window"] = (
        (df["mins_to_next_high_eur"] <= 30) |
        (df["mins_to_next_high_usd"] <= 30)
    ).astype(np.int8)

    df["post_news_window"] = (
        (df["mins_since_last_high_eur"] <= 60) |
        (df["mins_since_last_high_usd"] <= 60)
    ).astype(np.int8)

    df["high_impact_count_4h"] = _count_in_window(candle_ts, all_high, 240)

    return df


def calendar_feature_columns() -> list[str]:
    """Return the list of column names this module adds."""
    return [
        "mins_to_next_high_eur",
        "mins_to_next_high_usd",
        "mins_since_last_high_eur",
        "mins_since_last_high_usd",
        "mins_to_next_med_eur",
        "mins_to_next_med_usd",
        "in_news_window",
        "post_news_window",
        "high_impact_count_4h",
    ]


# ---------------------------------------------------------------------------
# Vector helpers  (numpy — no row-level Python loops over the feature df)
# ---------------------------------------------------------------------------

def _ts_array(events: pd.DataFrame, currency: str, impact: str) -> np.ndarray:
    if events.empty:
        return np.array([], dtype=np.int64)
    mask = (events["currency"] == currency) & (events["impact"] == impact)
    return np.sort(events.loc[mask, "event_ts"].values.astype(np.int64))


def _mins_to_next(candle_ts: np.ndarray, event_ts: np.ndarray) -> np.ndarray:
    """Minutes until the NEXT event after each candle. Capped at CAP_MINS."""
    if len(event_ts) == 0:
        return np.full(len(candle_ts), CAP_MINS, dtype=np.float32)

    result = np.empty(len(candle_ts), dtype=np.float32)
    for i, cts in enumerate(candle_ts):
        idx = np.searchsorted(event_ts, cts, side="right")
        result[i] = CAP_MINS if idx >= len(event_ts) else min(
            (event_ts[idx] - cts) / 60.0, CAP_MINS
        )
    return result


def _mins_since_last(candle_ts: np.ndarray, event_ts: np.ndarray) -> np.ndarray:
    """Minutes since the LAST event before each candle. Capped at CAP_MINS."""
    if len(event_ts) == 0:
        return np.full(len(candle_ts), CAP_MINS, dtype=np.float32)

    result = np.empty(len(candle_ts), dtype=np.float32)
    for i, cts in enumerate(candle_ts):
        idx = np.searchsorted(event_ts, cts, side="left") - 1
        result[i] = CAP_MINS if idx < 0 else min(
            (cts - event_ts[idx]) / 60.0, CAP_MINS
        )
    return result


def _count_in_window(candle_ts: np.ndarray,
                     event_ts: np.ndarray,
                     window_mins: int) -> np.ndarray:
    """Count events in (candle_ts, candle_ts + window_mins*60]."""
    if len(event_ts) == 0:
        return np.zeros(len(candle_ts), dtype=np.int8)

    window_secs = window_mins * 60
    result      = np.empty(len(candle_ts), dtype=np.int8)
    for i, cts in enumerate(candle_ts):
        lo = np.searchsorted(event_ts, cts,               side="right")
        hi = np.searchsorted(event_ts, cts + window_secs, side="right")
        result[i] = min(hi - lo, 127)
    return result