"""
model/predict.py  –  Load trained model and generate next-candle predictions.

KEY CHANGES vs original
-----------------------
1.  Uses the TUNED THRESHOLD saved in the model bundle (not a hardcoded 0.5
    or config.PREDICTION_THRESHOLD).  The threshold was optimised on the
    hold-out test set during training.

2.  Confidence is now defined relative to the tuned threshold, not just
    max(p_green, p_red).  A prediction only emits if the probability is
    at least MARGIN away from the threshold on the correct side.

3.  Properly handles the case where the saved feature_cols list differs
    from what the current feature engineering produces (model/data mismatch
    is reported clearly instead of silently crashing or giving garbage).

4.  Added a SANITY CHECK: if the model bundle's green_rate shows the OTC
    feed was significantly skewed at training time, a warning is logged.

5.  Added verbose debug output: raw probabilities, candle count, feature
    row count, and human-readable low-confidence messages.
"""

import sys
import os
import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config
from db import db_setup
from model.features import build_features, get_feature_columns

_bundle_cache = None
_bundle_mtime = None

# Minimum margin past the decision threshold to emit a prediction.
# e.g. if threshold=0.52 and MARGIN=0.03, we only predict green if p_green>=0.55
CONFIDENCE_MARGIN = 0.03


# ---------------------------------------------------------------------------
# Bundle loader
# ---------------------------------------------------------------------------

def _load_bundle():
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
        print(f"[predict] Model loaded: {version}  "
              f"threshold={threshold:.2f}  "
              f"train_green_rate={green_rate:.3f}")
        if not (0.35 <= green_rate <= 0.65):
            print("[predict] WARNING: training data had a skewed green/red "
                  "ratio — broker OTC feed may be biased.")
    return _bundle_cache


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_next_candle() -> dict | None:
    """
    Pull recent candles, engineer features, predict next candle direction.

    Returns:
        {
            "direction":     "green" | "red",
            "confidence":    float,   # margin past threshold (0–1)
            "p_green":       float,
            "p_red":         float,
            "threshold":     float,
            "model_version": str,
        }
        or None if prediction cannot be made / not confident enough.
    """
    bundle = _load_bundle()
    if bundle is None:
        return None

    model         = bundle["model"]
    scaler        = bundle["scaler"]
    feature_cols  = bundle["feature_cols"]
    model_version = bundle["model_version"]
    threshold     = bundle.get("threshold", config.PREDICTION_THRESHOLD)

    # Pull enough history for all indicators to warm up
    n_needed = max(config.LOOKBACK_CANDLES + 100, 150)
    candles  = db_setup.get_recent_candles(
        config.DISPLAY_SYMBOL, config.TIMEFRAME, n_needed
    )

    # ── DEBUG: candle count ──────────────────────────────────────────────
    print(f"[predict] Candles fetched from DB: {len(candles)} "
          f"(need at least 50)")

    if len(candles) < 50:
        print("[predict] ✗ Not enough candles for prediction.")
        return None

    df = build_features(candles)

    if df.empty:
        print("[predict] ✗ Feature build returned empty DataFrame.")
        return None

    # Verify feature columns match the bundle.
    # NOTE: current_cols will have MORE features than bundle_cols — that is
    # expected and normal.  train.py prunes correlated features before saving
    # the bundle, so the bundle always has fewer columns than features.py
    # produces.  The only real error is if the bundle needs a feature that
    # features.py no longer generates (a code regression).
    current_cols = set(get_feature_columns(df))
    bundle_cols  = set(feature_cols)
    missing      = bundle_cols - current_cols
    pruned_away  = current_cols - bundle_cols   # correlation-pruned — expected

    if missing:
        print(f"[predict] ✗ MISMATCH — {len(missing)} features the model needs "
              f"are missing from current data: {sorted(missing)[:5]}. "
              f"This means features.py was changed after training — retrain.")
        return None

    # Silently ignore pruned features (they were dropped during training
    # for being redundant; using them would not help and could hurt).
    if pruned_away:
        pass   # expected — no log spam

    df_feat = df.dropna(subset=feature_cols)

    # ── DEBUG: feature row count after dropna ────────────────────────────
    print(f"[predict] Feature rows after dropna: {len(df_feat)} "
          f"(need at least 1)")

    if df_feat.empty:
        print("[predict] ✗ No valid feature rows after dropna — "
              "rolling windows may need more history.")
        return None

    X_latest = df_feat[feature_cols].iloc[[-1]].copy()

    # Scale
    X_scaled = pd.DataFrame(
        scaler.transform(X_latest),
        columns=feature_cols,
        index=X_latest.index,
    )

    # Predict
    proba   = model.predict_proba(X_scaled)[0]   # [P(red=0), P(green=1)]
    p_red   = float(proba[0])
    p_green = float(proba[1])

    # ── DEBUG: raw probabilities ─────────────────────────────────────────
    need_green = threshold + CONFIDENCE_MARGIN
    need_red   = (1 - threshold) + CONFIDENCE_MARGIN
    print(f"[predict] Raw proba → p_green={p_green:.4f}  p_red={p_red:.4f}  "
          f"threshold={threshold:.4f}  margin={CONFIDENCE_MARGIN}")
    print(f"[predict] Need p_green≥{need_green:.4f} for GREEN  |  "
          f"p_red≥{need_red:.4f} for RED")

    # Use tuned threshold
    if p_green >= need_green:
        direction  = "green"
        confidence = p_green - threshold
    elif p_red >= need_red:
        direction  = "red"
        confidence = p_red - (1 - threshold)
    else:
        # ── Human-readable low-confidence message ────────────────────────
        if p_green > p_red:
            lean      = "GREEN"
            lean_prob = p_green
            shortfall = need_green - p_green
        else:
            lean      = "RED"
            lean_prob = p_red
            shortfall = need_red - p_red

        print(f"[predict] ✗ LOW CONFIDENCE — leaning {lean} "
              f"({lean_prob:.4f}) but {shortfall:.4f} short of required margin. "
              f"No trade.")
        return None

    return {
        "direction":     direction,
        "confidence":    round(confidence, 4),
        "p_green":       round(p_green, 4),
        "p_red":         round(p_red, 4),
        "threshold":     round(threshold, 4),
        "model_version": model_version,
    }


def clear_model_cache():
    """Force reload of model on next predict (useful after retraining)."""
    global _bundle_cache, _bundle_mtime
    _bundle_cache = None
    _bundle_mtime = None
    print("[predict] Model cache cleared.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    db_setup.init_db()
    result = predict_next_candle()
    if result:
        arrow = "↑ GREEN" if result["direction"] == "green" else "↓ RED"
        print(f"[predict] ✓ {arrow}  "
              f"conf={result['confidence']:.4f}  "
              f"p_green={result['p_green']:.4f}  "
              f"p_red={result['p_red']:.4f}  "
              f"threshold={result['threshold']:.4f}")
        print(f"[predict] Model: {result['model_version']}")
    else:
        print("[predict] No prediction emitted "
              "(insufficient data or below confidence margin).")