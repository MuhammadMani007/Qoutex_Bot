"""
data_import/csv_importer.py  –  Import historic OHLCV CSV files into SQL Server.

Supported CSV layouts (auto-detected):
  A) Pre-built OHLCV  : timestamp, open, high, low, close[, volume]
  B) Tick data        : timestamp, price  (aggregated into 1-min candles)

Timestamps can be:
  - Unix seconds (integer or float, e.g. 1700000000)
  - Unix milliseconds (auto-detected if value > 1e11)
  - ISO-8601 string  (e.g. "2024-01-15 09:30:00")
  - Any format pandas can parse

Files with or without header rows are supported. If no header row is
detected, default column names are assigned based on column count:
  2 cols -> timestamp, price
  5 cols -> timestamp, open, high, low, close
  6 cols -> timestamp, open, high, low, close, volume
  other  -> col0, col1, ...
"""

import sys
import os
import glob
import pandas as pd
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config
from db import db_setup
from scraper.candle_builder import CandleBuilder


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def import_csv_files(directory: str = None, pattern: str = "*.csv",
                     symbol: str = None, timeframe: str = None,
                     verbose: bool = True) -> dict:
    """
    Scan a directory for CSV files matching pattern and import them.

    Returns a summary dict:
        { "files": int, "inserted": int, "duplicates": int, "errors": list }
    """
    directory = directory or config.HISTORIC_DIR
    symbol    = symbol    or config.DISPLAY_SYMBOL
    timeframe = timeframe or config.TIMEFRAME

    os.makedirs(directory, exist_ok=True)
    files = sorted(glob.glob(os.path.join(directory, pattern)))

    if not files:
        print(f"[import] No CSV files found in: {directory}")
        print(f"         Drop your CSV files there and re-run.")
        return {"files": 0, "inserted": 0, "duplicates": 0, "errors": []}

    total_inserted = total_dupes = 0
    errors = []

    for fpath in files:
        fname = os.path.basename(fpath)
        if verbose:
            print(f"\n[import] ── {fname} ──")
        try:
            inserted, dupes = _import_single_file(
                fpath, symbol, timeframe, verbose
            )
            total_inserted += inserted
            total_dupes    += dupes
        except Exception as exc:
            msg = f"{fname}: {exc}"
            errors.append(msg)
            print(f"[import] ERROR – {msg}")

    print(f"\n[import] ══ SUMMARY ══")
    print(f"         Files processed : {len(files)}")
    print(f"         Rows inserted   : {total_inserted}")
    print(f"         Duplicates skip : {total_dupes}")
    if errors:
        print(f"         Errors          : {len(errors)}")
        for e in errors:
            print(f"           • {e}")

    db_total = db_setup.get_candle_count(symbol, timeframe)
    print(f"         DB total candles: {db_total}")

    return {
        "files":      len(files),
        "inserted":   total_inserted,
        "duplicates": total_dupes,
        "errors":     errors,
    }


def import_single_csv(filepath: str, symbol: str = None,
                      timeframe: str = None, verbose: bool = True):
    """Convenience wrapper for a single file."""
    symbol    = symbol    or config.DISPLAY_SYMBOL
    timeframe = timeframe or config.TIMEFRAME
    return _import_single_file(filepath, symbol, timeframe, verbose)


# ---------------------------------------------------------------------------
# Core importer
# ---------------------------------------------------------------------------

def _import_single_file(fpath: str, symbol: str, timeframe: str,
                        verbose: bool) -> tuple:
    df = _read_csv(fpath, verbose)
    layout = _detect_layout(df, verbose)

    if layout == "ohlcv":
        candles = _parse_ohlcv(df, verbose)
    elif layout == "tick":
        candles = _aggregate_ticks(df, verbose)
    else:
        raise ValueError(f"Cannot determine CSV layout. Columns: {list(df.columns)}")

    if not candles:
        print(f"[import]   No candles extracted.")
        return 0, 0

    inserted, dupes = db_setup.insert_candles_bulk(
        candles, symbol, timeframe, source="historical"
    )
    if verbose:
        ts_first = candles[0]["timestamp"]
        ts_last  = candles[-1]["timestamp"]
        print(f"[import]   Inserted: {inserted} | Dupes: {dupes}")
        print(f"[import]   Range: {_ts_str(ts_first)} → {_ts_str(ts_last)}")

    return inserted, dupes


# ---------------------------------------------------------------------------
# CSV reading
# ---------------------------------------------------------------------------

def _read_csv(fpath: str, verbose: bool) -> pd.DataFrame:
    """
    Read a CSV file robustly, handling:
      - Different separators (comma, semicolon, tab, pipe)
      - Files with no header row (auto-generates column names)
      - Odd / inconsistent formatting (falls back to python engine)

    Raises ValueError only if the file truly cannot be parsed by any method.
    """
    df = None
    sep_used = ","
    enc_used = "utf-8"

    encodings = ("utf-8", "utf-8-sig", "utf-16", "latin-1", "cp1252")

    # --- Pass 1: standard read, assume header row exists ---
    for enc in encodings:
        for sep in (",", ";", "\t", "|"):
            try:
                candidate = pd.read_csv(fpath, sep=sep, encoding=enc, low_memory=False)
                if candidate.shape[1] >= 2:
                    df = candidate
                    sep_used = sep
                    enc_used = enc
                    break
            except Exception:
                continue
        if df is not None:
            break

    # --- Pass 2: more lenient read (handles ragged/odd files, auto-detect sep) ---
    if df is None:
        for enc in encodings:
            for sep in (",", ";", "\t", "|", None):
                try:
                    candidate = pd.read_csv(fpath, sep=sep, encoding=enc,
                                             engine="python", low_memory=False)
                    if candidate.shape[1] >= 1:
                        df = candidate
                        sep_used = sep if sep is not None else ","
                        enc_used = enc
                        break
                except Exception:
                    continue
            if df is not None:
                break

    if df is None:
        raise ValueError(f"Could not read CSV file: {fpath}")

    # --- Detect missing header row ---
    if _looks_like_data_row(df.columns):
        if verbose:
            print(f"[import]   No header row detected — assigning default column names")
        ncols = df.shape[1]
        try:
            # Re-read from scratch with no header
            df2 = pd.read_csv(fpath, sep=sep_used, header=None,
                              names=_default_colnames(ncols), low_memory=False,
                              engine="python", encoding=enc_used)
            df = df2
        except Exception:
            # Fallback: push the misread "header" row back into the data
            old_header = list(df.columns)
            df.columns = _default_colnames(len(old_header))
            df.loc[-1] = old_header
            df.index = df.index + 1
            df = df.sort_index().reset_index(drop=True)
            for c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="ignore")

    if verbose:
        print(f"[import]   Shape: {df.shape}  |  Columns: {list(df.columns)}")

    # Normalise column names: lower-case, strip spaces
    df.columns = [str(c).lower().strip() for c in df.columns]
    return df


def _default_colnames(ncols: int) -> list:
    """
    Generate sensible default column names for headerless files based on
    common OHLC(V) / tick layouts.
    """
    if ncols == 2:
        return ["timestamp", "price"]
    elif ncols == 5:
        return ["timestamp", "open", "high", "low", "close"]
    elif ncols == 6:
        return ["timestamp", "open", "high", "low", "close", "volume"]
    else:
        return [f"col{i}" for i in range(ncols)]


def _looks_like_data_row(columns) -> bool:
    """
    Heuristic: if every "column name" parses as a number or a date/time
    string, the file almost certainly has no header row and pandas
    mistakenly treated the first data row as the header.
    """
    count = 0
    total = 0
    for c in columns:
        total += 1
        s = str(c).strip()

        # Numeric (int/float, including unix timestamps)
        try:
            float(s)
            count += 1
            continue
        except ValueError:
            pass

        # Date/time-like string
        try:
            parsed = pd.to_datetime(s, errors="raise")
            if not pd.isna(parsed):
                count += 1
                continue
        except Exception:
            pass

    return total > 0 and (count / total) >= 0.8


# ---------------------------------------------------------------------------
# Layout detection
# ---------------------------------------------------------------------------

def _detect_layout(df: pd.DataFrame, verbose: bool) -> str:
    """Return 'ohlcv', 'tick', or 'unknown'."""
    cols = set(df.columns)
    aliases = config.CSV_COLUMN_ALIASES

    has_ts    = any(a in cols for a in aliases["timestamp"])
    has_open  = any(a in cols for a in aliases["open"])
    has_high  = any(a in cols for a in aliases["high"])
    has_low   = any(a in cols for a in aliases["low"])
    has_close = any(a in cols for a in aliases["close"])
    has_price = "price" in cols or "bid" in cols or "ask" in cols or "mid" in cols

    # Fuzzy fallback: some exports use odd timestamp column names like
    # "Etc/UTC", "Gmt time", "local time", etc. — match by substring.
    if not has_ts:
        ts_substrings = ("time", "date", "utc", "gmt", "ts")
        has_ts = any(
            any(sub in c for sub in ts_substrings)
            for c in cols
        )

    if has_ts and has_open and has_high and has_low and has_close:
        layout = "ohlcv"
    elif has_ts and has_price:
        layout = "tick"
    elif has_ts and has_close and not has_open:
        layout = "tick"   # close-only treated as tick price
    else:
        layout = "unknown"

    if verbose:
        print(f"[import]   Detected layout: {layout.upper()}")
    return layout


def _find_ts_col(df: pd.DataFrame) -> str:
    """Find the timestamp column, falling back to fuzzy substring match."""
    aliases = config.CSV_COLUMN_ALIASES
    for a in aliases["timestamp"]:
        if a in df.columns:
            return a
    ts_substrings = ("time", "date", "utc", "gmt", "ts")
    for c in df.columns:
        if any(sub in c for sub in ts_substrings):
            return c
    return None


# ---------------------------------------------------------------------------
# OHLCV parser
# ---------------------------------------------------------------------------

def _parse_ohlcv(df: pd.DataFrame, verbose: bool) -> list:
    aliases = config.CSV_COLUMN_ALIASES

    def _find(col_key):
        for a in aliases[col_key]:
            if a in df.columns:
                return a
        return None

    ts_col    = _find_ts_col(df)
    open_col  = _find("open")
    high_col  = _find("high")
    low_col   = _find("low")
    close_col = _find("close")
    vol_col   = _find("volume")

    if ts_col is None:
        raise ValueError("No timestamp/date column found")

    df = df.copy()
    df["_ts"]    = _parse_timestamps(df[ts_col])
    df["_open"]  = pd.to_numeric(df[open_col],  errors="coerce")
    df["_high"]  = pd.to_numeric(df[high_col],  errors="coerce")
    df["_low"]   = pd.to_numeric(df[low_col],   errors="coerce")
    df["_close"] = pd.to_numeric(df[close_col], errors="coerce")
    df["_vol"]   = pd.to_numeric(df[vol_col],   errors="coerce") if vol_col else 1.0

    df = df.dropna(subset=["_ts", "_open", "_high", "_low", "_close"])
    df = df.sort_values("_ts").reset_index(drop=True)

    if verbose:
        print(f"[import]   Valid rows: {len(df)}")

    candles = []
    for _, row in df.iterrows():
        candles.append({
            "timestamp": int(row["_ts"]),
            "open":      float(row["_open"]),
            "high":      float(row["_high"]),
            "low":       float(row["_low"]),
            "close":     float(row["_close"]),
            "volume":    float(row["_vol"]) if not pd.isna(row["_vol"]) else 1.0,
        })
    return candles


# ---------------------------------------------------------------------------
# Tick aggregator
# ---------------------------------------------------------------------------

def _aggregate_ticks(df: pd.DataFrame, verbose: bool) -> list:
    aliases = config.CSV_COLUMN_ALIASES

    def _find(col_key):
        for a in aliases[col_key]:
            if a in df.columns:
                return a
        return None

    ts_col = _find_ts_col(df)
    # Price column: prefer "price", then "close", then "bid", then "ask"
    price_col = None
    for c in ("price", "close", "c", "bid", "ask", "mid"):
        if c in df.columns:
            price_col = c
            break

    if ts_col is None:
        raise ValueError("No timestamp/date column found")
    if price_col is None:
        raise ValueError("No price/close column found for tick data")

    df = df.copy()
    df["_ts"]    = _parse_timestamps(df[ts_col])
    df["_price"] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=["_ts", "_price"]).sort_values("_ts")

    if verbose:
        print(f"[import]   Tick rows: {len(df)} — aggregating into 1-min candles...")

    builder = CandleBuilder(timeframe_seconds=config.TIMEFRAME_SECONDS)
    candles = []
    for _, row in df.iterrows():
        c = builder.add_tick(float(row["_ts"]), float(row["_price"]))
        if c:
            candles.append(c)

    last = builder.force_close_current()
    if last:
        candles.append(last)

    if verbose:
        print(f"[import]   Candles built: {len(candles)}")
    return candles


# ---------------------------------------------------------------------------
# Timestamp normalisation
# ---------------------------------------------------------------------------

def _parse_timestamps(series: pd.Series) -> pd.Series:
    """
    Convert a mixed-format timestamp series to Unix seconds (int64).
    Handles: unix seconds, unix milliseconds, ISO strings, Excel serial dates.
    """
    # Try numeric first
    numeric = pd.to_numeric(series, errors="coerce")

    if numeric.notna().mean() > 0.9:
        vals = numeric.dropna()

        # Excel serial date range: ~1899-12-30 + N days.
        # Values roughly 20000-60000 correspond to years ~2024-2064 —
        # far too small to be plausible unix-second timestamps (which are
        # in the billions for any modern date), so treat them as Excel
        # serial dates rather than raw unix seconds.
        is_excel_serial = (vals > 1000) & (vals < 100000)

        if is_excel_serial.mean() > 0.5:
            dt = pd.to_datetime(numeric, unit="D", origin="1899-12-30",
                                 errors="coerce", utc=True)
            return _datetime_to_unix_seconds(dt)

        # Detect milliseconds: if values are > year 3000 in seconds, assume ms
        threshold = 32503680000  # 3000-01-01 in seconds
        is_ms = vals > threshold
        if is_ms.mean() > 0.5:
            numeric = numeric / 1000.0
        return numeric.round().astype("Int64")

    # Try datetime strings
    try:
        dt = pd.to_datetime(series, utc=True, errors="coerce")
        if dt.notna().mean() > 0.9:
            return _datetime_to_unix_seconds(dt)
    except Exception:
        pass

    # Fallback: let pandas do its best
    dt = pd.to_datetime(series, errors="coerce", utc=True)
    return _datetime_to_unix_seconds(dt)


def _datetime_to_unix_seconds(dt: pd.Series) -> pd.Series:
    """
    Convert a (possibly tz-aware) datetime64 series to Unix seconds,
    independent of the underlying storage resolution (ns/us/ms/s) —
    pandas 2.x/3.x may use any of these depending on how values were
    parsed, and a naive .astype(int64) // 1e9 assumes nanoseconds,
    silently producing wildly wrong (e.g. 1970-era) results otherwise.
    """
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    seconds = (dt - epoch) // pd.Timedelta(seconds=1)
    return seconds.astype("Int64")


def _ts_str(unix_ts: int) -> str:
    return pd.Timestamp(unix_ts, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")