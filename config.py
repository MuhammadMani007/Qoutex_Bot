# """
# config.py  –  Central configuration for the Quotex EUR/USD prediction bot.

# CHANGES vs original
# -------------------
# - MIN_CANDLES_TO_TRAIN: lowered to 50,000 so you can start training sooner
#   (200k rows is overkill and most are stale OTC synthetic data anyway).
# - RETRAIN_EVERY_N_CANDLES: raised to 500 (was 50).  Retraining every 50
#   candles (50 minutes) is far too frequent — the model has no time to
#   accumulate meaningful new signal, and the constant retraining burns CPU
#   while the live collector is also running.
# - PREDICTION_THRESHOLD: removed dependency — predict.py now uses the tuned
#   threshold saved in the model bundle.  The value here is only the fallback.
# - LOOKBACK_CANDLES: raised to 50 so lag features have enough history.
# """

# import os

# # ---------------------------------------------------------------------------
# # Paths
# # ---------------------------------------------------------------------------
# BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
# DATA_DIR     = os.path.join(BASE_DIR, "data")
# HISTORIC_DIR = os.path.join(DATA_DIR, "historic")
# SESSION_PATH = os.path.join(DATA_DIR, "session.json")
# MODEL_PATH   = os.path.join(DATA_DIR, "model.pkl")
# SCALER_PATH  = os.path.join(DATA_DIR, "scaler.pkl")
# LABEL_PATH   = os.path.join(DATA_DIR, "label_enc.pkl")

# # ---------------------------------------------------------------------------
# # Trading pair
# # ---------------------------------------------------------------------------
# SYMBOL            = "EURUSD"
# DISPLAY_SYMBOL    = "EURUSD"
# TIMEFRAME         = "1m"
# TIMEFRAME_SECONDS = 60

# # ---------------------------------------------------------------------------
# # Quotex URL
# # ---------------------------------------------------------------------------
# QUOTEX_URL = "https://market-qx.trade/en/demo-trade"

# # ---------------------------------------------------------------------------
# # Browser
# # ---------------------------------------------------------------------------
# HEADLESS = False

# # ---------------------------------------------------------------------------
# # SQL Server connection
# # ---------------------------------------------------------------------------
# DB_SERVER   = "localhost"
# DB_NAME     = "quotex_EURUSD"
# DB_DRIVER   = "ODBC Driver 17 for SQL Server"
# DB_USER     = ""
# DB_PASSWORD = ""

# def get_connection_string() -> str:
#     if DB_USER:
#         return (
#             f"DRIVER={{{DB_DRIVER}}};"
#             f"SERVER={DB_SERVER};"
#             f"DATABASE={DB_NAME};"
#             f"UID={DB_USER};"
#             f"PWD={DB_PASSWORD};"
#         )
#     return (
#         f"DRIVER={{{DB_DRIVER}}};"
#         f"SERVER={DB_SERVER};"
#         f"DATABASE={DB_NAME};"
#         f"Trusted_Connection=yes;"
#     )

# # ---------------------------------------------------------------------------
# # Model / training
# # ---------------------------------------------------------------------------

# # Start training once we have at least this many candles.
# # 50k 1-minute candles = ~35 days of data — enough for meaningful patterns.
# # The original 200,000 means you never retrain on fresh data.
# MIN_CANDLES_TO_TRAIN = 50_000

# # Retrain every N NEW candles (not every 50 minutes — that's too frequent).
# # 500 candles = ~8 hours of new data before each retrain.
# RETRAIN_EVERY_N_CANDLES = 500

# # How many recent candles to pull for live prediction feature engineering.
# # Needs to be large enough for all rolling windows (max=26) + lag (max=10)
# # + warmup buffer.
# LOOKBACK_CANDLES = 50

# # Fallback confidence threshold (predict.py prefers the tuned value in bundle)
# PREDICTION_THRESHOLD = 0.52

# # LightGBM hyper-parameters
# # Changes vs original:
# #   - n_estimators: 300 (was 400) — fewer trees, less overfitting on noise
# #   - num_leaves: 15 (was 31) — shallower trees generalise better on noisy data
# #   - min_child_samples: 50 (was 20) — require more samples per leaf
# #   - reg_alpha / reg_lambda: 0.5 / 0.5 (was 0.1) — stronger regularisation
# LGBM_PARAMS = {
#     "objective":          "binary",
#     "metric":             "binary_logloss",
#     "boosting_type":      "gbdt",
#     "n_estimators":       300,
#     "learning_rate":      0.03,
#     "num_leaves":         15,         # ← reduced (less overfit)
#     "max_depth":          4,          # ← explicit cap (was -1 = unlimited)
#     "min_child_samples":  50,         # ← increased (more regularisation)
#     "subsample":          0.7,
#     "subsample_freq":     1,
#     "colsample_bytree":   0.7,
#     "reg_alpha":          0.5,        # ← stronger L1
#     "reg_lambda":         0.5,        # ← stronger L2
#     "random_state":       42,
#     "n_jobs":             -1,
#     "verbose":            -1,
# }

# # ---------------------------------------------------------------------------
# # CSV import settings
# # ---------------------------------------------------------------------------
# CSV_COLUMN_ALIASES = {
#     "timestamp": ["timestamp", "time", "date", "datetime", "open_time", "ts"],
#     "open":      ["open", "o"],
#     "high":      ["high", "h"],
#     "low":       ["low", "l"],
#     "close":     ["close", "c"],
#     "volume":    ["volume", "vol", "v", "tick_count"],
# }


"""
config.py  –  Central configuration for the Quotex EUR/USD prediction bot.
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
NEWS_DB_SERVER   = "localhost"          # ← change if on a different machine
NEWS_DB_NAME     = "EURUSD15min" # ← SET THIS to your other project's DB name
NEWS_DB_DRIVER   = "ODBC Driver 17 for SQL Server"
NEWS_DB_USER     = ""                  # ← leave blank for Windows auth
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