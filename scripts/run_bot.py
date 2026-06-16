"""
scripts/run_bot.py  –  Main entry point for the live prediction bot.

Workflow:
    1. Ensure DB schema exists
    2. Open browser with saved session
    3. Intercept WebSocket ticks for EUR/USD
    4. Build 1-min candles, store them, predict next candle direction
    5. Retrain model every N candles automatically
    
FIX: Imports PlattCalibratedModel BEFORE any model loading to avoid
     pickle deserialization errors.
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# ────────────────────────────────────────────────────────────────────
# CRITICAL FIX: Import custom model class BEFORE loading pickled models
# ────────────────────────────────────────────────────────────────────
# When joblib loads the saved model, it needs the PlattCalibratedModel
# class definition to be already in memory. Without this import, you get:
#   AttributeError: module '__main__' has no attribute 'PlattCalibratedModel'

try:
    from model.train import PlattCalibratedModel
    _MODEL_CLASS_LOADED = True
except ImportError as e:
    _MODEL_CLASS_LOADED = False
    print(f"[init] ⚠ WARNING: Could not import PlattCalibratedModel: {e}")
    print("[init] Predictions will fail if a trained model exists.")
    print("[init] Fix: Ensure model/train.py contains PlattCalibratedModel class,")
    print("[init]      or retrain the model with a standard sklearn classifier.\n")
except Exception as e:
    _MODEL_CLASS_LOADED = False
    print(f"[init] ⚠ Unexpected error loading model class: {e}\n")

# ────────────────────────────────────────────────────────────────────

from db import db_setup
from scraper.live_collector import run
from scraper.session_manager import profile_exists

if __name__ == "__main__":
    print("=" * 60)
    print("  Quotex EUR/USD Prediction Bot")
    print("=" * 60)

    import config

    # ── Verify session exists (persistent profile, not session.json) ──
    if not profile_exists():
        print("\nERROR: No session found.")
        print("  Run first:  python scraper/session_manager.py\n")
        sys.exit(1)

    print(f"  Symbol    : {config.SYMBOL}")
    print(f"  Timeframe : {config.TIMEFRAME}")
    print(f"  DB Server : {config.DB_SERVER}")
    print(f"  DB Name   : {config.DB_NAME}")
    print()

    db_setup.init_db()

    total = db_setup.get_candle_count(config.DISPLAY_SYMBOL, config.TIMEFRAME)
    print(f"  Candles in DB: {total}")

    if total < config.MIN_CANDLES_TO_TRAIN:
        print(
            f"\n  NOTE: You have {total} candles. The model needs "
            f"{config.MIN_CANDLES_TO_TRAIN} to start training.\n"
            f"  Tip: Run  python scripts/import_history.py --train  "
            f"to load historic data first.\n"
        )
    else:
        model_exists = os.path.exists(config.MODEL_PATH)
        status = 'Found ✓' if model_exists else f'Not found – will train after first {config.RETRAIN_EVERY_N_CANDLES} candles'
        print(f"  Model file   : {status}")
        
        # Warn if model exists but class couldn't be loaded
        if model_exists and not _MODEL_CLASS_LOADED:
            print("\n  ⚠ WARNING: Model file exists but PlattCalibratedModel class")
            print("            could not be imported. Predictions will fail!")
            print("            See error message above for details.\n")

    print()
    run()