"""
db/db_setup.py  –  SQL Server access layer.
All raw SQL lives here; every other module calls these functions.
"""

import sys
import os
import pyodbc

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config


# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

def _conn():
    return pyodbc.connect(config.get_connection_string(), autocommit=False)


# ---------------------------------------------------------------------------
# Schema initialisation  (idempotent – safe to call every startup)
# ---------------------------------------------------------------------------

def init_db():
    with _conn() as cn:
        cur = cn.cursor()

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
            [open]        FLOAT         NOT NULL,
            high        FLOAT         NOT NULL,
            low         FLOAT         NOT NULL,
            [close]       FLOAT         NOT NULL,
            volume      FLOAT         NOT NULL,
            source      NVARCHAR(20)  NOT NULL DEFAULT 'live',
            created_at  DATETIME2     DEFAULT GETUTCDATE(),
            CONSTRAINT uq_candle UNIQUE (symbol, timeframe, timestamp)
        )
        """)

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
            model_version    NVARCHAR(50),
            actual_dir       NVARCHAR(10)  NULL,
            correct          INT           NULL,
            created_at       DATETIME2     DEFAULT GETUTCDATE()
        )
        """)

        cn.commit()
    print("[db] Schema ready.")


# ---------------------------------------------------------------------------
# Candle writes
# ---------------------------------------------------------------------------

def insert_candle(symbol, timeframe, timestamp, open_, high, low, close,
                  volume, source="live") -> bool:
    """Returns True if inserted, False if duplicate."""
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
                        source: str = "historical"):
    """
    Insert a list of candle dicts. Returns (inserted_count, duplicate_count).
    Each dict must have: timestamp, [open], high, low, [close], volume.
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
                INSERT INTO candles (symbol, timeframe, timestamp, [open], high,
                                     low, [close], volume, source)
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


# ---------------------------------------------------------------------------
# Candle reads
# ---------------------------------------------------------------------------

def get_candle_count(symbol: str, timeframe: str) -> int:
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


# ---------------------------------------------------------------------------
# Prediction writes / reads
# ---------------------------------------------------------------------------

def insert_prediction(symbol, timeframe, target_timestamp, based_on_timestamp,
                      predicted_direction, confidence, model_version):
    sql = """
        INSERT INTO predictions (symbol, timeframe, target_timestamp,
                                 based_on_ts, predicted_dir, confidence,
                                 model_version)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, symbol, timeframe, target_timestamp,
                    based_on_timestamp, predicted_direction,
                    confidence, model_version)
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


def get_prediction_accuracy(symbol: str, timeframe: str,
                            last_n: int = 50):
    """Returns (total_evaluated, correct, accuracy_pct)."""
    sql = """
        SELECT TOP (?) correct
        FROM predictions
        WHERE symbol=? AND timeframe=?
          AND correct IS NOT NULL
        ORDER BY created_at DESC
    """
    with _conn() as cn:
        cur = cn.cursor()
        cur.execute(sql, last_n, symbol, timeframe)
        rows = [r[0] for r in cur.fetchall()]

    total   = len(rows)
    correct = sum(rows)
    acc     = (correct / total * 100) if total else 0.0
    return total, correct, acc