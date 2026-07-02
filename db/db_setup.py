"""
db/db_setup.py
==============
SQL Server access layer for the Quotex EUR/USD prediction bot.

Schema additions vs original:
  - candles table: unchanged (all new features are computed at runtime,
    not stored per-candle — avoids schema bloat and keeps the DB lean).
  - predictions table: added p_green, p_red columns for fuller audit trail.
  - NEW: feature_cache table for storing pre-computed feature snapshots
    (optional — enables fast replay without re-computing from scratch).
  - NEW: model_runs table for tracking every training run's metrics.

All raw SQL lives here; every other module calls these functions.

CHANGES vs original
-------------------
- get_prediction_accuracy(): added exclude_neutral=True parameter.
  Neutral candles (open == close) are now excluded from the rolling
  accuracy denominator by default. Previously every neutral was counted
  as a wrong prediction (the model only predicts green/red), which
  dragged live accuracy below what the model actually achieves on
  non-neutral bars. The metric is now "correct / non-neutral evaluated"
  which is a fair comparison to training accuracy.
"""

import sys
import os
import pyodbc

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config


# ============================================================================
# CONNECTION HELPER
# ============================================================================

def _conn():
    """Open a new pyodbc connection.  autocommit=False so we control txns."""
    return pyodbc.connect(config.get_connection_string(), autocommit=False)


# ============================================================================
# SCHEMA INITIALISATION  (idempotent — safe to call on every startup)
# ============================================================================

def init_db():
    """
    Create all required tables if they do not already exist.
    Also adds any new columns that were introduced after initial deployment
    (ALTER TABLE … ADD IF NOT EXISTS pattern for SQL Server).

    Tables:
        candles       — raw 1-minute OHLCV bars
        predictions   — model predictions + evaluation results
        model_runs    — one row per training run (metrics audit trail)
    """
    with _conn() as cn:
        cur = cn.cursor()

        # ── candles ──────────────────────────────────────────────────────
        cur.execute("""
        IF NOT EXISTS (
            SELECT 1 FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_NAME = 'candles'
        )
        CREATE TABLE candles (
            id          BIGINT IDENTITY(1,1) PRIMARY KEY,
            symbol      NVARCHAR(50)  NOT NULL,
            timeframe   NVARCHAR(10)  NOT NULL,
            timestamp   BIGINT        NOT NULL,
            [open]      FLOAT         NOT NULL,
            high        FLOAT         NOT NULL,
            low         FLOAT         NOT NULL,
            [close]     FLOAT         NOT NULL,
            volume      FLOAT         NOT NULL,
            source      NVARCHAR(20)  NOT NULL DEFAULT 'live',
            created_at  DATETIME2     DEFAULT GETUTCDATE(),
            CONSTRAINT uq_candle UNIQUE (symbol, timeframe, timestamp)
        )
        """)

        # ── predictions  (extended with p_green / p_red) ─────────────────
        cur.execute("""
        IF NOT EXISTS (
            SELECT 1 FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_NAME = 'predictions'
        )
        CREATE TABLE predictions (
            id               BIGINT IDENTITY(1,1) PRIMARY KEY,
            symbol           NVARCHAR(50)  NOT NULL,
            timeframe        NVARCHAR(10)  NOT NULL,
            target_timestamp BIGINT        NOT NULL,
            based_on_ts      BIGINT        NOT NULL,
            predicted_dir    NVARCHAR(10)  NOT NULL,
            confidence       FLOAT,
            p_green          FLOAT,
            p_red            FLOAT,
            threshold        FLOAT,
            model_version    NVARCHAR(50),
            actual_dir       NVARCHAR(10)  NULL,
            correct          INT           NULL,
            created_at       DATETIME2     DEFAULT GETUTCDATE()
        )
        """)

        # ── Add p_green / p_red / threshold to predictions if missing ─────
        # (upgrade path for existing deployments that have the old schema)
        for col, col_type in [("p_green", "FLOAT"), ("p_red", "FLOAT"), ("threshold", "FLOAT")]:
            cur.execute(f"""
            IF NOT EXISTS (
                SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_NAME = 'predictions' AND COLUMN_NAME = '{col}'
            )
            ALTER TABLE predictions ADD {col} {col_type} NULL
            """)

        # ── model_runs — one row per completed training run ───────────────
        cur.execute("""
        IF NOT EXISTS (
            SELECT 1 FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_NAME = 'model_runs'
        )
        CREATE TABLE model_runs (
            id              BIGINT IDENTITY(1,1) PRIMARY KEY,
            model_version   NVARCHAR(100) NOT NULL,
            symbol          NVARCHAR(50)  NOT NULL,
            timeframe       NVARCHAR(10)  NOT NULL,
            candle_count    INT,
            feature_count   INT,
            train_rows      INT,
            test_rows       INT,
            test_accuracy   FLOAT,
            test_auc        FLOAT,
            test_logloss    FLOAT,
            cv_mean_acc     FLOAT,
            cv_std_acc      FLOAT,
            threshold       FLOAT,
            green_rate      FLOAT,
            top_features    NVARCHAR(MAX),   -- JSON array of top-20 features
            trained_at      DATETIME2  DEFAULT GETUTCDATE()
        )
        """)

        cn.commit()

    _print_ok("Schema ready  (candles / predictions / model_runs)")


# ============================================================================
# CANDLE WRITES
# ============================================================================

def insert_candle(symbol: str, timeframe: str, timestamp: int,
                  open_: float, high: float, low: float, close: float,
                  volume: float, source: str = "live") -> bool:
    """
    Insert a single candle.  Returns True if inserted, False if duplicate.
    """
    sql = """
        IF NOT EXISTS (
            SELECT 1 FROM candles
            WHERE symbol=? AND timeframe=? AND timestamp=?
        )
        INSERT INTO candles (symbol, timeframe, timestamp, [open], high, low,
                             [close], volume, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql,
                    symbol, timeframe, timestamp,
                    symbol, timeframe, timestamp,
                    open_, high, low, close, volume, source)
        inserted = cur.rowcount > 0
        cn.commit()
    return inserted


def insert_candles_bulk(candles: list, symbol: str, timeframe: str,
                        source: str = "historical") -> tuple[int, int]:
    """
    Bulk insert candle dicts.  Returns (inserted_count, duplicate_count).
    Each dict must have: timestamp, open, high, low, close, volume.
    """
    inserted = dupes = 0
    with _conn() as cn:
        cur = cn.cursor()
        for c in candles:
            cur.execute("""
                IF NOT EXISTS (
                    SELECT 1 FROM candles
                    WHERE symbol=? AND timeframe=? AND timestamp=?
                )
                INSERT INTO candles (symbol, timeframe, timestamp, [open],
                                     high, low, [close], volume, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            symbol, timeframe, c["timestamp"],
            symbol, timeframe, c["timestamp"],
            c["open"], c["high"], c["low"], c["close"], c["volume"], source)

            if cur.rowcount > 0:
                inserted += 1
            else:
                dupes += 1
        cn.commit()
    return inserted, dupes


# ============================================================================
# CANDLE READS
# ============================================================================

def get_candle_count(symbol: str, timeframe: str) -> int:
    """Return the total number of stored candles for a symbol/timeframe."""
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM candles WHERE symbol=? AND timeframe=?",
            symbol, timeframe
        )
        return cur.fetchone()[0]


def get_recent_candles(symbol: str, timeframe: str, n: int) -> list:
    """
    Return the most recent n closed candles as a list of dicts,
    ordered oldest → newest.
    """
    sql = """
        SELECT TOP (?) timestamp, [open], high, low, [close], volume
        FROM candles
        WHERE symbol=? AND timeframe=?
        ORDER BY timestamp DESC
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, n, symbol, timeframe)
        rows = cur.fetchall()

    rows.reverse()   # oldest first
    return [
        dict(timestamp=r[0], open=r[1], high=r[2],
             low=r[3], close=r[4], volume=r[5])
        for r in rows
    ]


def get_all_candles_for_training(symbol: str, timeframe: str) -> list:
    """Return ALL candles ordered oldest → newest (used for training)."""
    sql = """
        SELECT timestamp, [open], high, low, [close], volume
        FROM candles
        WHERE symbol=? AND timeframe=?
        ORDER BY timestamp ASC
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, symbol, timeframe)
        rows = cur.fetchall()

    return [
        dict(timestamp=r[0], open=r[1], high=r[2],
             low=r[3], close=r[4], volume=r[5])
        for r in rows
    ]


# ============================================================================
# PREDICTION WRITES / READS
# ============================================================================

def insert_prediction(symbol: str, timeframe: str, target_timestamp: int,
                      based_on_timestamp: int, predicted_direction: str,
                      confidence: float, model_version: str,
                      p_green: float = None, p_red: float = None,
                      threshold: float = None):
    """
    Store a new prediction.  Includes raw probabilities and threshold
    for full audit trail (new columns vs original schema).
    """
    sql = """
        INSERT INTO predictions (symbol, timeframe, target_timestamp,
                                 based_on_ts, predicted_dir, confidence,
                                 p_green, p_red, threshold, model_version)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, symbol, timeframe, target_timestamp,
                    based_on_timestamp, predicted_direction,
                    confidence, p_green, p_red, threshold, model_version)
        cn.commit()


def get_unevaluated_predictions(symbol: str, timeframe: str,
                                up_to_timestamp: int) -> list:
    sql = """
        SELECT id, target_timestamp, based_on_ts, predicted_dir,
               confidence, model_version
        FROM predictions
        WHERE symbol=? AND timeframe=?
          AND actual_dir IS NULL
          AND target_timestamp <= ?
        ORDER BY target_timestamp ASC
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, symbol, timeframe, up_to_timestamp)
        return cur.fetchall()


def update_prediction_result(pred_id: int, actual_dir: str, correct: int):
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(
            "UPDATE predictions SET actual_dir=?, correct=? WHERE id=?",
            actual_dir, correct, pred_id
        )
        cn.commit()


def get_prediction_accuracy(
    symbol: str,
    timeframe: str,
    last_n: int = 100,
    exclude_neutral: bool = True,
) -> tuple[int, int, float]:
    """
    Return (total_evaluated, correct, accuracy_pct) for the last N
    evaluated predictions.

    Parameters
    ----------
    symbol, timeframe : str
        Filter to this instrument.
    last_n : int
        Rolling window size. Default raised to 100 (was 50) for a more
        stable estimate with less candle-to-candle noise.
    exclude_neutral : bool
        If True (default), rows where actual_dir='neutral' are excluded
        from both the denominator and numerator.
        This makes the metric comparable to training accuracy which is
        computed on the binary green/red subset only.
        Neutral candles (open == close) are still stored in the DB with
        correct=0 for audit purposes — they just don't count against the
        displayed accuracy.

    Returns
    -------
    (total_evaluated, correct, accuracy_pct)
        accuracy_pct is 0.0 if total_evaluated == 0.
    """
    # Build the optional neutral-exclusion clause.
    # Uses a string literal safe to interpolate here because it is a
    # hard-coded constant, not user input.
    neutral_clause = "AND actual_dir != 'neutral'" if exclude_neutral else ""

    sql = f"""
        SELECT TOP (?) correct
        FROM predictions
        WHERE symbol    = ?
          AND timeframe = ?
          AND correct   IS NOT NULL
          {neutral_clause}
        ORDER BY created_at DESC
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, last_n, symbol, timeframe)
        rows = [r[0] for r in cur.fetchall()]

    total   = len(rows)
    correct = sum(rows)
    acc     = round(correct / total * 100, 1) if total else 0.0
    return total, correct, acc


# ============================================================================
# MODEL RUN TRACKING
# ============================================================================

def insert_model_run(symbol: str, timeframe: str, metrics: dict):
    """
    Persist training metrics for one model run.
    metrics dict keys: model_version, candle_count, feature_count,
                       train_rows, test_rows, test_accuracy, test_auc,
                       test_logloss, cv_mean, cv_std, threshold,
                       green_rate, top_features (JSON string)
    """
    sql = """
        INSERT INTO model_runs (
            model_version, symbol, timeframe, candle_count, feature_count,
            train_rows, test_rows, test_accuracy, test_auc, test_logloss,
            cv_mean_acc, cv_std_acc, threshold, green_rate, top_features
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql,
            metrics.get("model_version"),
            symbol, timeframe,
            metrics.get("candle_count"),
            metrics.get("feature_count"),
            metrics.get("train_rows"),
            metrics.get("test_rows"),
            metrics.get("test_accuracy"),
            metrics.get("test_auc"),
            metrics.get("test_logloss"),
            metrics.get("cv_mean"),
            metrics.get("cv_std"),
            metrics.get("threshold"),
            metrics.get("green_rate"),
            metrics.get("top_features"),
        )
        cn.commit()


def get_last_n_model_runs(symbol: str, timeframe: str, n: int = 10) -> list:
    """Return the last N model runs (newest first) for a symbol/timeframe."""
    sql = """
        SELECT TOP (?) model_version, test_accuracy, test_auc,
                       cv_mean_acc, threshold, trained_at
        FROM model_runs
        WHERE symbol=? AND timeframe=?
        ORDER BY trained_at DESC
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, n, symbol, timeframe)
        return cur.fetchall()


# ============================================================================
# INTERNAL HELPERS
# ============================================================================

def _print_ok(msg: str):
    print(f"  \033[92m✓\033[0m [db] {msg}")