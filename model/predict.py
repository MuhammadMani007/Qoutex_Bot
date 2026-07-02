"""
model/predict.py
================
Load the trained model bundle and generate next-candle predictions.

Key behaviours:
  1. Uses the TUNED THRESHOLD saved in the model bundle (not a hardcoded
     value). The threshold was optimised on the hold-out test set.

  2. Confidence is defined as the margin PAST the tuned threshold.
     A prediction is only emitted if p >= threshold + CONFIDENCE_MARGIN_*.

  3. Properly handles feature column mismatches between the saved bundle
     and the current feature-engineering code.

  4. Populates Group 23 (Prediction Confidence Features) on the last row
     so they are available to any downstream consumer (dashboard, logs).

  5. Skew warning if training green_rate was outside 35-65%.

  6. Model bundle is hot-reloaded if the .pkl file is updated on disk
     (automatic after retraining without needing a process restart).

CHANGES vs previous version
----------------------------
1. ASYMMETRIC CONFIDENCE MARGINS replacing single CONFIDENCE_MARGIN=0.08.
   After fixing the RED bias the test-set directional analysis showed:
     GREEN precision = 0.6174  (weaker)
     RED   precision = 0.6704  (stronger)
   Using identical margins for both directions ignores this real difference.
   CONFIDENCE_MARGIN_GREEN = 0.10  (stricter — GREEN calls less reliable)
   CONFIDENCE_MARGIN_RED   = 0.08  (same as before — RED calls more reliable)
   The 0.02 gap mirrors the ~0.053 precision gap between the two classes.
   Recalibrate after 100+ live non-neutral evaluated trades by checking
   per-direction precision in the predictions table.

2. Model load message updated to show both margins.

3. Decision block and debug output updated to use per-direction margins.
"""

from __future__ import annotations

import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config
from db import db_setup
from model.features import build_features, get_feature_columns

# ============================================================================
# CONSTANTS
# ============================================================================

# Asymmetric confidence margins — one per direction.
#
# Why asymmetric?
# After fixing the RED bias, the test-set directional analysis showed:
#   GREEN precision = 0.6174  (weaker — model less reliable on GREEN calls)
#   RED   precision = 0.6704  (stronger — model more reliable on RED calls)
#
# A symmetric margin treats both directions identically, which is wrong when
# the model has demonstrably different precision per class. By requiring a
# larger margin for GREEN we filter out the lower-quality GREEN calls while
# still capturing RED calls at a slightly lower bar where the model is better.
#
# CONFIDENCE_MARGIN_GREEN = 0.10  → p_green >= threshold + 0.10
# CONFIDENCE_MARGIN_RED   = 0.08  → p_red   >= (1-threshold) + 0.08
#
# These values are derived from the precision gap (0.6704 - 0.6174 = 0.053).
# The 0.02 difference in margins reflects that gap. Adjust after observing
# live precision per direction over at least 100 non-neutral evaluated trades.
CONFIDENCE_MARGIN_GREEN = 0.10
CONFIDENCE_MARGIN_RED   = 0.08

# Regime filter: skip prediction if current ATR < this fraction of its
# 50-bar rolling mean. Below ~0.60 the market is in a tight range and
# our momentum/trend features have no directional edge.
REGIME_ATR_RATIO_MIN = 0.60

# Feature sanity bounds: reject the prediction row if these M1 features
# fall outside the expected range (proxy for distribution shift).
# RSI is always 0-100 by definition; ATR_PCT > 0.20 on EURUSD M1 is
# extremely unusual (0.03-0.08 is typical).
FEATURE_BOUNDS = {
    "rsi_14":  (0.0, 100.0),
    "atr_pct": (0.0,   0.20),
}

# Number of M1 candles to fetch for prediction.
N_PREDICT_CANDLES = 4000

# ANSI colours
_G  = "\033[92m"
_Y  = "\033[93m"
_R  = "\033[91m"
_B  = "\033[94m"
_NC = "\033[0m"

# ============================================================================
# BUNDLE CACHE  (hot-reload on file change)
# ============================================================================

_bundle_cache: dict | None = None
_bundle_mtime: float | None = None


def _load_bundle() -> dict | None:
    global _bundle_cache, _bundle_mtime

    if not os.path.exists(config.MODEL_PATH):
        return None

    mtime = os.path.getmtime(config.MODEL_PATH)
    if _bundle_cache is None or mtime != _bundle_mtime:
        _bundle_cache = joblib.load(config.MODEL_PATH)
        _bundle_mtime = mtime

        version    = _bundle_cache.get("model_version", "unknown")
        threshold  = _bundle_cache.get("threshold", 0.5)
        green_rate = _bundle_cache.get("green_rate", 0.5)
        test_acc   = _bundle_cache.get("test_accuracy", 0.0)

        print(
            f"\n  {_B}▶  Model loaded{_NC}\n"
            f"  │  Version      : {version}\n"
            f"  │  Threshold    : {threshold:.2f}\n"
            f"  │  Test acc     : {_G if test_acc >= 0.52 else _Y}{test_acc:.4f}{_NC}\n"
            f"  │  Green rate   : {green_rate:.3f} (training data)\n"
            f"  │  Margin GREEN : {CONFIDENCE_MARGIN_GREEN:.2f}  "
            f"Margin RED: {CONFIDENCE_MARGIN_RED:.2f}  "
            f"Regime filter: ATR≥{REGIME_ATR_RATIO_MIN:.2f}"
        )

        if not (0.35 <= green_rate <= 0.65):
            print(
                f"  {_Y}⚠{_NC}  Training data had a skewed green/red ratio — "
                "broker OTC feed may be biased."
            )

    return _bundle_cache


# ============================================================================
# PUBLIC API
# ============================================================================

def predict_next_candle() -> dict | None:
    """
    Pull recent candles, engineer features, predict next-candle direction.

    Returns
    -------
    dict with keys:
        direction           "green" | "red"
        confidence          float  — margin past threshold (0-1)
        p_green             float  — raw calibrated probability
        p_red               float  — 1 - p_green
        threshold           float  — decision threshold used
        model_version       str
        prediction_probability float  — same as max(p_green, p_red)
        confidence_score    float  — same as confidence
        signal_strength     float  — confidence x |candle_streak|
        regime_ok           bool   — True if regime filter passed
    or None if prediction cannot be made / confidence too low / bad regime.
    """
    bundle = _load_bundle()
    if bundle is None:
        _log_debug("No model bundle found at " + config.MODEL_PATH)
        return None

    model         = bundle["model"]
    scaler        = bundle["scaler"]
    feature_cols  = bundle["feature_cols"]
    model_version = bundle["model_version"]
    threshold     = bundle.get("threshold", config.PREDICTION_THRESHOLD)

    # ── Fetch candles ──────────────────────────────────────────────────────
    n_needed = max(config.LOOKBACK_CANDLES + 350, N_PREDICT_CANDLES)
    candles  = db_setup.get_recent_candles(
        config.DISPLAY_SYMBOL, config.TIMEFRAME, n_needed
    )
    _log_debug(
        f"Candles fetched: {len(candles)}  "
        f"(need >= {N_PREDICT_CANDLES} for HTF EMA warm-up)"
    )

    if len(candles) < 50:
        _log_debug("Not enough candles for prediction.")
        return None

    # ── Build features ─────────────────────────────────────────────────────
    df = build_features(candles)

    if df.empty:
        _log_debug(
            "Feature build returned empty DataFrame.\n"
            "  Possible cause: not enough candles for HTF EMA warm-up.\n"
            f"  Fetched: {len(candles)} M1 candles -> "
            f"~{len(candles)//60} H1 bars.\n"
            "  H1 EMA-50 needs ~50 H1 bars. Increase N_PREDICT_CANDLES "
            "or wait for more candles to accumulate."
        )
        return None

    # ── Verify feature columns match the bundle ────────────────────────────
    current_cols = set(get_feature_columns(df))
    bundle_cols  = set(feature_cols)
    missing      = bundle_cols - current_cols

    if missing:
        _log_debug(
            f"MISMATCH — {len(missing)} features the model needs are missing "
            f"from current data: {sorted(missing)[:5]}. "
            "This means features.py was changed after training — retrain."
        )
        return None

    # ── Select the last valid row ──────────────────────────────────────────
    df_feat = df.dropna(subset=feature_cols)
    _log_debug(f"Feature rows after dropna: {len(df_feat)}")

    if df_feat.empty:
        _log_debug("No valid feature rows after dropna.")
        return None

    last_row = df_feat.iloc[-1]
    X_latest = df_feat[feature_cols].iloc[[-1]].copy()

    # ── Regime filter ──────────────────────────────────────────────────────
    regime_ok = _check_regime(df_feat)
    if not regime_ok:
        _log_debug(
            f"REGIME FILTER — market is ranging / low volatility.  No trade.\n"
            f"  (ATR ratio below {REGIME_ATR_RATIO_MIN:.2f} threshold)"
        )
        return None

    # ── Feature sanity bounds ──────────────────────────────────────────────
    for feat, (lo, hi) in FEATURE_BOUNDS.items():
        if feat in last_row.index:
            val = float(last_row[feat])
            if not (lo <= val <= hi):
                _log_debug(
                    f"FEATURE BOUNDS — {feat}={val:.4f} outside "
                    f"[{lo}, {hi}]. Possible data quality issue.  No trade."
                )
                return None

    # ── Scale ──────────────────────────────────────────────────────────────
    X_scaled = pd.DataFrame(
        scaler.transform(X_latest),
        columns=feature_cols,
        index=X_latest.index,
    )

    # ── Predict ────────────────────────────────────────────────────────────
    proba   = model.predict_proba(X_scaled)[0]   # [P(red=0), P(green=1)]
    p_red   = float(proba[0])
    p_green = float(proba[1])

    # Asymmetric thresholds: GREEN requires more conviction than RED
    # because GREEN precision (0.6174) < RED precision (0.6704) on test set.
    need_green = threshold + CONFIDENCE_MARGIN_GREEN
    need_red   = (1 - threshold) + CONFIDENCE_MARGIN_RED

    _log_debug(
        f"p_green={p_green:.4f}  p_red={p_red:.4f}  "
        f"threshold={threshold:.4f}  "
        f"margin_g={CONFIDENCE_MARGIN_GREEN}  margin_r={CONFIDENCE_MARGIN_RED}\n"
        f"  Need p_green>={need_green:.4f} for GREEN  |  "
        f"p_red>={need_red:.4f} for RED"
    )

    # ── Decision ───────────────────────────────────────────────────────────
    if p_green >= need_green:
        direction  = "green"
        confidence = p_green - threshold
    elif p_red >= need_red:
        direction  = "red"
        confidence = p_red - (1 - threshold)
    else:
        lean      = "GREEN" if p_green > p_red else "RED"
        lean_prob = p_green if p_green > p_red else p_red
        need      = need_green if p_green > p_red else need_red
        shortfall = need - lean_prob
        _log_debug(
            f"LOW CONFIDENCE — leaning {lean} ({lean_prob:.4f}) "
            f"but {shortfall:.4f} short of margin.  No trade."
        )
        return None

    # ── Group 23: Prediction Confidence Features ───────────────────────────
    streak_col      = last_row.get("candle_streak", 0)
    signal_strength = round(confidence * abs(streak_col), 4)

    return {
        # Core prediction
        "direction":              direction,
        "confidence":             round(confidence, 4),
        "p_green":                round(p_green, 4),
        "p_red":                  round(p_red, 4),
        "threshold":              round(threshold, 4),
        "model_version":          model_version,
        "regime_ok":              True,
        # Group 23 — Prediction Confidence Features
        "prediction_probability": round(max(p_green, p_red), 4),
        "confidence_score":       round(confidence, 4),
        "signal_strength":        signal_strength,
    }


def clear_model_cache():
    """Force reload of model on next predict (useful after retraining)."""
    global _bundle_cache, _bundle_mtime
    _bundle_cache = None
    _bundle_mtime = None
    print(f"  {_Y}⚠{_NC}  Model cache cleared — will reload on next prediction.")


# ============================================================================
# REGIME FILTER
# ============================================================================

def _check_regime(df_feat: pd.DataFrame) -> bool:
    """
    Return True if the current market regime is suitable for prediction.

    Uses the ATR-based volatility ratio:
        current_atr / rolling_mean_50_atr < REGIME_ATR_RATIO_MIN  -> ranging

    Falls back to True if the ATR column is unavailable so a missing column
    never silently blocks all trades.
    """
    if "atr_14" not in df_feat.columns:
        return True

    atr_series = df_feat["atr_14"]

    if len(atr_series) < 10:
        return True

    current_atr = float(atr_series.iloc[-1])
    lookback    = min(50, len(atr_series))
    mean_atr    = float(atr_series.iloc[-lookback:].mean())

    if mean_atr <= 0:
        return True

    atr_ratio = current_atr / mean_atr
    _log_debug(
        f"Regime check: ATR={current_atr:.6f}  "
        f"mean_ATR_50={mean_atr:.6f}  "
        f"ratio={atr_ratio:.3f}  "
        f"min_required={REGIME_ATR_RATIO_MIN:.2f}  "
        f"-> {'OK' if atr_ratio >= REGIME_ATR_RATIO_MIN else 'SKIP (ranging)'}"
    )

    return atr_ratio >= REGIME_ATR_RATIO_MIN


# ============================================================================
# INTERNAL HELPERS
# ============================================================================

def _log_debug(msg: str):
    """Verbose debug output prefixed with [predict]."""
    print(f"  {_B}│{_NC}  [predict] {msg}")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    db_setup.init_db()
    result = predict_next_candle()

    if result:
        arrow  = f"{_G}↑ GREEN{_NC}" if result["direction"] == "green" else f"{_R}↓ RED{_NC}"
        conf_c = _G if result["confidence"] >= 0.10 else _Y

        print(
            f"\n  ╔══════════════════════════════════════╗\n"
            f"  ║  PREDICTION: {arrow:<28}  ║\n"
            f"  ╠══════════════════════════════════════╣\n"
            f"  ║  p_green    = {result['p_green']:.4f}                  ║\n"
            f"  ║  p_red      = {result['p_red']:.4f}                  ║\n"
            f"  ║  confidence = {conf_c}{result['confidence']:.4f}{_NC}                  ║\n"
            f"  ║  threshold  = {result['threshold']:.4f}                  ║\n"
            f"  ║  strength   = {result['signal_strength']:.4f}                  ║\n"
            f"  ╚══════════════════════════════════════╝\n"
            f"  Model: {result['model_version']}"
        )
    else:
        print(f"\n  {_R}✗{_NC}  No prediction emitted "
              "(insufficient data, below confidence margin, or regime filter).")