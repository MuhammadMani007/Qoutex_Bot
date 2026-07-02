"""
scripts/run_bot.py
==================
Main entry point for the Quotex EUR/USD prediction bot.

Startup sequence:
  1. Import PlattCalibratedModel BEFORE any pickle loading (critical)
  2. Verify DB schema (creates tables if missing, adds new columns)
  3. Validate session profile exists
  4. Print status banner
  5. Launch live collector
"""

from __future__ import annotations

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# ── CRITICAL: import PlattCalibratedModel before any joblib.load call ────────
# joblib deserialisation needs the class definition already in memory.
# Without this import you get:
#   AttributeError: module '__main__' has no attribute 'PlattCalibratedModel'
try:
    from model.train import PlattCalibratedModel
    _MODEL_CLASS_LOADED = True
except ImportError as e:
    _MODEL_CLASS_LOADED = False
    print(f"\n  \033[93m⚠\033[0m  Could not import PlattCalibratedModel: {e}")
    print("      Predictions will fail if a trained model exists.\n")
except Exception as e:
    _MODEL_CLASS_LOADED = False
    print(f"\n  \033[93m⚠\033[0m  Unexpected error loading model class: {e}\n")

# ─────────────────────────────────────────────────────────────────────────────

import config
from db import db_setup
from scraper.live_collector import run
from scraper.session_manager import profile_exists

# ANSI colours
_G  = "\033[92m"
_Y  = "\033[93m"
_R  = "\033[91m"
_B  = "\033[94m"
_W  = "\033[97m"
_NC = "\033[0m"


def _banner():
    print(
        f"\n  {_W}╔══════════════════════════════════════════════════════╗{_NC}\n"
        f"  {_W}║      Quotex EUR/USD Prediction Bot  v2.0             ║{_NC}\n"
        f"  {_W}╚══════════════════════════════════════════════════════╝{_NC}\n"
    )


def _status_row(label: str, value: str, ok: bool | None = None):
    if ok is True:
        icon = f"{_G}✓{_NC}"
    elif ok is False:
        icon = f"{_R}✗{_NC}"
    else:
        icon = f"{_B}│{_NC}"
    print(f"  {icon}  {label:<22} {value}")


if __name__ == "__main__":
    _banner()

    # ── Session check ────────────────────────────────────────────────────
    if not profile_exists():
        print(
            f"  {_R}✗{_NC}  No session profile found.\n"
            f"       Run first:  python scraper/session_manager.py\n"
        )
        sys.exit(1)

    # ── Config summary ───────────────────────────────────────────────────
    _status_row("Symbol",     config.SYMBOL)
    _status_row("Timeframe",  config.TIMEFRAME)
    _status_row("DB Server",  config.DB_SERVER)
    _status_row("DB Name",    config.DB_NAME)
    _status_row("News DB",    config.NEWS_DB_NAME)
    _status_row("Min candles to train", f"{config.MIN_CANDLES_TO_TRAIN:,}")
    _status_row("Retrain every",        f"{config.RETRAIN_EVERY_N_CANDLES} candles")
    print()

    # ── DB schema init ───────────────────────────────────────────────────
    db_setup.init_db()

    # ── Candle count ─────────────────────────────────────────────────────
    total = db_setup.get_candle_count(config.DISPLAY_SYMBOL, config.TIMEFRAME)
    has_enough = total >= config.MIN_CANDLES_TO_TRAIN
    _status_row("Candles in DB", f"{total:,}", ok=has_enough)

    if not has_enough:
        shortfall = config.MIN_CANDLES_TO_TRAIN - total
        print(
            f"\n  {_Y}⚠{_NC}  Need {shortfall:,} more candles before model training.\n"
            f"       Tip: run  python scripts/import_history.py --train\n"
            f"       to load historic data first.\n"
        )

    # ── Model file ───────────────────────────────────────────────────────
    model_exists = os.path.exists(config.MODEL_PATH)
    if model_exists:
        _status_row("Model file", f"Found ✓  ({config.MODEL_PATH})", ok=True)
        if not _MODEL_CLASS_LOADED:
            print(
                f"\n  {_R}✗{_NC}  Model file exists but PlattCalibratedModel "
                "class could not be imported!\n"
                "       Predictions WILL fail.  "
                "Ensure model/train.py is intact and retry.\n"
            )
    else:
        status = (
            f"Not found — will train after "
            f"{config.RETRAIN_EVERY_N_CANDLES} new candles"
        )
        _status_row("Model file", status, ok=None)

    # ── Recent model runs ─────────────────────────────────────────────────
    try:
        runs = db_setup.get_last_n_model_runs(
            config.DISPLAY_SYMBOL, config.TIMEFRAME, n=3
        )
        if runs:
            print(f"\n  {_W}Recent model runs:{_NC}")
            for r in runs:
                acc_c = _G if r[1] >= 0.52 else (_Y if r[1] >= 0.50 else _R)
                print(
                    f"  {_B}│{_NC}  {r[0][:40]:<42}  "
                    f"acc={acc_c}{r[1]:.4f}{_NC}  "
                    f"auc={r[2]:.4f}  "
                    f"thr={r[4]:.2f}  "
                    f"{str(r[5])[:16]}"
                )
    except Exception:
        pass   # model_runs table may not exist yet on first run

    print(f"\n  {'─' * 56}\n")

    # ── Launch ────────────────────────────────────────────────────────────
    run()