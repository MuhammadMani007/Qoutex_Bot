"""
config.py  -  Central configuration for the Quotex EUR/USD prediction bot.

CHANGES vs previous version
----------------------------
- LGBM_PARAMS: added is_unbalance=True.
  Training data had green=46.4% / red=53.6%. Without correction LightGBM
  learns to predict RED disproportionately because it minimises loss on
  the majority class. is_unbalance=True tells LightGBM to automatically
  adjust the positive-class weight so GREEN and RED contribute equally to
  the gradient, removing the systematic RED bias observed in live trading
  (model was predicting RED 88% of the time on a 50/50 market).

  NOTE: do NOT add scale_pos_weight alongside is_unbalance — they conflict.
  The explicit sample_weight passed in train.py provides the same correction
  at the sample level; both together give the strongest de-biasing.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(BASE_DIR, "data")
HISTORIC_DIR = os.path.join(DATA_DIR, "historic")
SESSION_PATH = os.path.join(DATA_DIR, "session.json")
MODEL_PATH   = os.path.join(DATA_DIR, "model.pkl")
SCALER_PATH  = os.path.join(DATA_DIR, "scaler.pkl")
LABEL_PATH   = os.path.join(DATA_DIR, "label_enc.pkl")

# ---------------------------------------------------------------------------
# Trading pair
# ---------------------------------------------------------------------------
SYMBOL            = "EURUSD"
DISPLAY_SYMBOL    = "EURUSD"
TIMEFRAME         = "1m"
TIMEFRAME_SECONDS = 60

# ---------------------------------------------------------------------------
# Quotex URL
# ---------------------------------------------------------------------------
QUOTEX_URL = "https://market-qx.trade/en/demo-trade"

# ---------------------------------------------------------------------------
# Browser
# ---------------------------------------------------------------------------
HEADLESS = False

# ---------------------------------------------------------------------------
# SQL Server connection  (this project's own DB — candles + predictions)
# ---------------------------------------------------------------------------
DB_SERVER   = "localhost"
DB_NAME     = "quotex_EURUSD"
DB_DRIVER   = "ODBC Driver 17 for SQL Server"
DB_USER     = ""
DB_PASSWORD = ""

def get_connection_string() -> str:
    if DB_USER:
        return (
            f"DRIVER={{{DB_DRIVER}}};"
            f"SERVER={DB_SERVER};"
            f"DATABASE={DB_NAME};"
            f"UID={DB_USER};"
            f"PWD={DB_PASSWORD};"
        )
    return (
        f"DRIVER={{{DB_DRIVER}}};"
        f"SERVER={DB_SERVER};"
        f"DATABASE={DB_NAME};"
        f"Trusted_Connection=yes;"
    )

# Alias used by calendar_features.py for this project's own DB
DB_CONNECTION_STRING = get_connection_string()

# ---------------------------------------------------------------------------
# External News DB  (your OTHER project's DB — news_events table lives here)
# Fill in the server/db/credentials for that project's SQL Server instance.
# If it's on the same server, just change NEWS_DB_NAME.
# ---------------------------------------------------------------------------
NEWS_DB_SERVER   = "localhost"          # <- change if on a different machine
NEWS_DB_NAME     = "EURUSD15min"        # <- SET THIS to your other project's DB name
NEWS_DB_DRIVER   = "ODBC Driver 17 for SQL Server"
NEWS_DB_USER     = ""                   # <- leave blank for Windows auth
NEWS_DB_PASSWORD = ""

def get_news_connection_string() -> str:
    if NEWS_DB_USER:
        return (
            f"DRIVER={{{NEWS_DB_DRIVER}}};"
            f"SERVER={NEWS_DB_SERVER};"
            f"DATABASE={NEWS_DB_NAME};"
            f"UID={NEWS_DB_USER};"
            f"PWD={NEWS_DB_PASSWORD};"
        )
    return (
        f"DRIVER={{{NEWS_DB_DRIVER}}};"
        f"SERVER={NEWS_DB_SERVER};"
        f"DATABASE={NEWS_DB_NAME};"
        f"Trusted_Connection=yes;"
    )

NEWS_DB_CONNECTION_STRING = get_news_connection_string()

# ---------------------------------------------------------------------------
# Model / training
# ---------------------------------------------------------------------------
MIN_CANDLES_TO_TRAIN    = 50_000
RETRAIN_EVERY_N_CANDLES = 500
LOOKBACK_CANDLES        = 50
PREDICTION_THRESHOLD    = 0.52

# ---------------------------------------------------------------------------
# LightGBM hyper-parameters
# ---------------------------------------------------------------------------
LGBM_PARAMS = {
    "objective":          "binary",
    "metric":             "binary_logloss",
    "boosting_type":      "gbdt",
    "n_estimators":       300,
    "learning_rate":      0.03,
    "num_leaves":         15,
    "max_depth":          4,
    "min_child_samples":  50,
    "subsample":          0.7,
    "subsample_freq":     1,
    "colsample_bytree":   0.7,
    "reg_alpha":          0.5,
    "reg_lambda":         0.5,
    "is_unbalance":       True,   # <- NEW: auto-correct GREEN/RED class imbalance
    "random_state":       42,
    "n_jobs":             -1,
    "verbose":            -1,
}

# ---------------------------------------------------------------------------
# CSV import settings
# ---------------------------------------------------------------------------
CSV_COLUMN_ALIASES = {
    "timestamp": ["timestamp", "time", "date", "datetime", "open_time", "ts"],
    "open":      ["open", "o"],
    "high":      ["high", "h"],
    "low":       ["low", "l"],
    "close":     ["close", "c"],
    "volume":    ["volume", "vol", "v", "tick_count"],
}