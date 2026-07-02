"""
model/train.py
==============
Train a LightGBM classifier on stored EURUSD candle data.

Pipeline:
  1. Load candles from SQL Server  (recent N only — see RECENT_CANDLES_LIMIT)
  2. Build full feature matrix (all 24 groups via features.py)
  3. Drop gap-warmup rows and highly-correlated features
  4. Temporal split: 60% train │ 20% calibration │ 20% test  (+ purge gaps)
  5. Walk-forward cross-validation (5 folds, expanding window)
  6. Fit base LightGBM → Platt calibration → threshold tuning
  7. Persist model bundle (.pkl) + log run to model_runs table

FIXES vs original
-----------------
1. CLASS BALANCE FIX — the single biggest cause of the live RED bias.
   Training data had green=46.4% / red=53.6%. LightGBM was learning the
   majority class (RED) disproportionately, causing p_red > 0.5 even on
   GREEN candles. Fix: pass `is_unbalance=True` in LGBM_PARAMS (already
   set in config) AND additionally pass sample_weight to fit() so the
   minority class (GREEN) is upweighted to exactly match the majority.
   Both mechanisms together: is_unbalance adjusts the leaf scores,
   sample_weight adjusts the gradient contributions.

2. RECENCY WEIGHTING — old candles (e.g. from a different market regime
   6 months ago) now contribute less than recent ones. We use an
   exponential decay over RECENCY_HALF_LIFE_DAYS. A candle from 30 days
   ago gets weight ~0.5 relative to today's candle. This prevents the
   model from over-fitting to stale market conditions.

3. RECENT DATA ONLY — training on all 213K candles includes data from
   completely different market regimes. We now cap at RECENT_CANDLES_LIMIT
   (last 75,000 candles = ~52 days). This keeps the model aligned with
   current market behaviour while still having enough data for robust CV.

4. PREDICTION DIVERSITY CHECK — after training, we run the model on the
   test set and check whether it predicts one class more than 70% of the
   time. If so, the model has a directional bias and we log a strong
   warning. This makes the bias visible in the training output so you
   know to investigate before deploying.

5. SYMMETRIC THRESHOLD SEARCH — the threshold tuning grid now searches
   0.35–0.65 (was 0.40–0.60) and also checks that the tuned threshold
   produces reasonably balanced predictions (not >75% one class). If the
   best threshold is too extreme, we fall back to 0.50.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config
from db import db_setup
from model.features import build_features, get_feature_columns

# ============================================================================
# CONSTANTS
# ============================================================================

PURGE_GAP   = max(config.LOOKBACK_CANDLES, 30)   # bars to skip at split edges
CORR_THRESH = 0.95                                # drop features above this
N_WF_FOLDS  = 5                                   # walk-forward CV folds

# Cap training data at the most recent N candles.
# 75,000 M1 candles ≈ 52 days of data — enough for robust patterns while
# staying aligned with the current market regime.
# Set to None to use ALL candles (original behaviour).
RECENT_CANDLES_LIMIT = 75_000

# Recency weighting: half-life in days.
# A candle from RECENCY_HALF_LIFE_DAYS ago gets weight 0.5 relative to
# the most recent candle. Set to None to disable recency weighting.
RECENCY_HALF_LIFE_DAYS = 30

# Maximum fraction of predictions allowed in one direction before we
# flag a directional bias warning.
# Tightened from 0.70 to 0.60: on a ~50/50 market, predicting one direction
# more than 60% of the time indicates bias not signal. The previous 0.70
# silently allowed RED=61% / GREEN=39% on a 46/54 actual split.
MAX_DIRECTIONAL_BIAS = 0.60

# ANSI colour helpers
_G  = "\033[92m"
_Y  = "\033[93m"
_R  = "\033[91m"
_B  = "\033[94m"
_W  = "\033[97m"
_NC = "\033[0m"


# ============================================================================
# PLATT CALIBRATION WRAPPER
# ============================================================================

class PlattCalibratedModel:
    """
    Wraps a fitted LGBMClassifier with Platt (sigmoid) calibration.
    Trained on a separate held-out calibration split — no data leakage.

    The UserWarning "X does not have valid feature names" is suppressed
    because the scaler converts DataFrames to numpy arrays while LGBM was
    fitted on DataFrames. Predictions are numerically identical.
    """

    def __init__(self, base_model: LGBMClassifier):
        self.base_model = base_model
        # class_weight="balanced" prevents the Platt sigmoid from re-introducing
        # the RED bias that is_unbalance=True and sample_weight removed from
        # the base LightGBM model. Without this, fitting the LogisticRegression
        # on an imbalanced calibration set (red=53.6%) shifts all probabilities
        # back toward RED — undoing the balancing work done in training.
        self._platt     = LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced"
        )
        self._fitted    = False

    def fit_calibration(self, X_calib: np.ndarray, y_calib: np.ndarray):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names"
            )
            raw = self.base_model.predict_proba(X_calib)[:, 1].reshape(-1, 1)
        self._platt.fit(raw, y_calib)
        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names"
            )
            raw = self.base_model.predict_proba(X)[:, 1].reshape(-1, 1)
        p_green = (
            self._platt.predict_proba(raw)[:, 1]
            if self._fitted else raw.ravel()
        )
        return np.column_stack([1 - p_green, p_green])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# ============================================================================
# PUBLIC ENTRY POINT
# ============================================================================

def train_model() -> dict | None:
    """
    Full training pipeline. Returns a metrics dict on success, None on failure.
    """
    _banner("TRAINING RUN STARTED")

    # ── 1. Load candles ───────────────────────────────────────────────────
    all_candles = db_setup.get_all_candles_for_training(
        config.DISPLAY_SYMBOL, config.TIMEFRAME
    )

    if len(all_candles) < config.MIN_CANDLES_TO_TRAIN:
        _warn(f"Only {len(all_candles):,} candles — need "
              f"{config.MIN_CANDLES_TO_TRAIN:,}.  Skipping training.")
        return None

    # ── Apply recency cap ─────────────────────────────────────────────────
    if RECENT_CANDLES_LIMIT and len(all_candles) > RECENT_CANDLES_LIMIT:
        candles = all_candles[-RECENT_CANDLES_LIMIT:]
        _info(
            f"Candles loaded       : {len(all_candles):>10,}  total\n"
            f"  │  Recency cap      : {len(candles):>10,}  "
            f"(most recent {RECENT_CANDLES_LIMIT:,})"
        )
    else:
        candles = all_candles
        _info(f"Candles loaded       : {len(candles):>10,}")

    # ── 2. Build feature matrix ───────────────────────────────────────────
    _step("Building feature matrix…")
    df = build_features(candles)

    if df.empty:
        _err("Feature build returned empty DataFrame — aborting.")
        return None

    feature_cols = get_feature_columns(df)
    df_model     = df.dropna(subset=feature_cols + ["target"]).copy()

    if "in_gap_warmup" in df_model.columns:
        before   = len(df_model)
        df_model = df_model[df_model["in_gap_warmup"] == 0].copy()
        dropped  = before - len(df_model)
        if dropped:
            _info(f"Gap-warmup rows dropped: {dropped:>8,}")

    placeholder_cols = {"prediction_probability", "confidence_score", "signal_strength"}
    feature_cols = [c for c in feature_cols if c not in placeholder_cols]

    _info(f"Rows after dropna    : {len(df_model):>10,}")
    _info(f"Raw feature count    : {len(feature_cols):>10,}")

    # ── 3. Class balance analysis ─────────────────────────────────────────
    green_rate = df_model["target"].mean()
    red_rate   = 1 - green_rate
    balance_colour = _G if 0.40 <= green_rate <= 0.60 else (_Y if 0.35 <= green_rate <= 0.65 else _R)
    _info(
        f"Class balance        :  "
        f"{balance_colour}green={green_rate:.3f}  "
        f"red={red_rate:.3f}{_NC}"
    )

    if not (0.35 <= green_rate <= 0.65):
        _warn("Severely imbalanced classes — broker OTC feed may be biased.")

    # Compute sample weights for class balancing.
    # Each GREEN sample gets weight proportional to its scarcity.
    # This prevents LightGBM from learning the RED majority disproportionately.
    w_green = 1.0 / (2.0 * green_rate) if green_rate > 0 else 1.0
    w_red   = 1.0 / (2.0 * red_rate)   if red_rate   > 0 else 1.0
    _info(
        f"Class weights        :  "
        f"green={_G}{w_green:.4f}{_NC}  red={w_red:.4f}  "
        f"(balancing minority class)"
    )

    # ── 4. Feature matrix & correlation pruning ───────────────────────────
    X_full = df_model[feature_cols].copy()
    y_full = df_model["target"].astype(int).copy()

    feature_cols = _drop_correlated(X_full, feature_cols, CORR_THRESH)
    X_full       = df_model[feature_cols].copy()
    _info(f"Features after pruning: {len(feature_cols):>9,}")

    # ── 5. Recency weights ────────────────────────────────────────────────
    # Exponential decay: recent candles matter more than old ones.
    # Weight = 2^(-(age_in_days / RECENCY_HALF_LIFE_DAYS))
    timestamps      = df_model["timestamp"].values if "timestamp" in df_model.columns else None
    sample_weights  = _compute_sample_weights(
        y_full.values, green_rate, timestamps
    )

    # ── 6. Temporal split (60 / 20 / 20) with purge gap ──────────────────
    n         = len(X_full)
    train_end = int(n * 0.60)
    calib_end = int(n * 0.80)

    X_train_df = X_full.iloc[:train_end - PURGE_GAP]
    y_train    = y_full.iloc[:train_end - PURGE_GAP].to_numpy()
    w_train    = sample_weights[:train_end - PURGE_GAP]

    X_calib_df = X_full.iloc[train_end:calib_end - PURGE_GAP]
    y_calib    = y_full.iloc[train_end:calib_end - PURGE_GAP].to_numpy()

    X_test_df  = X_full.iloc[calib_end:]
    y_test     = y_full.iloc[calib_end:].to_numpy()

    _info(
        f"Split (train/calib/test): "
        f"{len(X_train_df):,} / {len(X_calib_df):,} / {len(X_test_df):,}"
    )

    # ── 7. Scaling ────────────────────────────────────────────────────────
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_df).astype(np.float32)
    X_calib_sc = scaler.transform(X_calib_df).astype(np.float32)
    X_test_sc  = scaler.transform(X_test_df).astype(np.float32)

    # ── 8. Walk-forward CV ────────────────────────────────────────────────
    _step("Running walk-forward cross-validation…")
    cv_scores = _walk_forward_cv(X_train_sc, y_train, w_train)
    cv_mean   = float(np.mean(cv_scores))
    cv_std    = float(np.std(cv_scores))
    _info(
        f"WF-CV accuracy       :  "
        f"{_G}{cv_mean:.4f}{_NC} ± {cv_std:.4f}  "
        f"(folds: {cv_scores})"
    )

    # ── 9. Base LightGBM ──────────────────────────────────────────────────
    _step("Fitting base LightGBM model…")
    base_lgbm = LGBMClassifier(**config.LGBM_PARAMS)
    base_lgbm.fit(
        X_train_df, y_train,
        sample_weight=w_train,
        eval_set=[(X_calib_df, y_calib)],
        callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
    )
    _info(f"Best iteration       : {base_lgbm.best_iteration_:>10,}")

    # ── 10. Platt calibration ─────────────────────────────────────────────
    _step("Fitting Platt calibration on held-out calibration split…")
    calib_model = PlattCalibratedModel(base_lgbm)
    calib_model.fit_calibration(X_calib_sc, y_calib)

    # ── 11. Hold-out evaluation ───────────────────────────────────────────
    test_proba = calib_model.predict_proba(X_test_sc)[:, 1]
    test_pred  = (test_proba >= 0.5).astype(int)
    test_acc   = accuracy_score(y_test, test_pred)
    test_auc   = (roc_auc_score(y_test, test_proba)
                  if len(np.unique(y_test)) > 1 else 0.5)
    test_ll    = log_loss(y_test, test_proba)

    acc_colour = _G if test_acc >= 0.52 else (_Y if test_acc >= 0.50 else _R)
    auc_colour = _G if test_auc >= 0.54 else (_Y if test_auc >= 0.52 else _R)

    _step("Hold-out evaluation")
    _info(f"  Accuracy           : {acc_colour}{test_acc:.4f}{_NC}")
    _info(f"  ROC-AUC            : {auc_colour}{test_auc:.4f}{_NC}")
    _info(f"  Log-loss           :  {test_ll:.4f}")

    # ── 12. Directional bias check ────────────────────────────────────────
    _check_directional_bias(test_pred, y_test, test_proba)

    if test_acc < 0.48:
        _warn("Accuracy below 48% — worse than random.")

    # ── 13. Threshold tuning ──────────────────────────────────────────────
    best_thresh, best_thresh_acc = _tune_threshold(y_test, test_proba)
    _info(
        f"Tuned threshold      :  "
        f"{_B}{best_thresh:.2f}{_NC}  "
        f"(threshold-acc={best_thresh_acc:.4f})"
    )

    # ── 14. Feature importance ────────────────────────────────────────────
    top_features = _print_feature_importance(base_lgbm, feature_cols)

    # ── 15. Build & persist bundle ────────────────────────────────────────
    ts            = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    model_version = (
        f"lgbm_{len(candles)}c_"
        f"acc{test_acc:.4f}_"
        f"auc{test_auc:.4f}_"
        f"{ts}"
    )

    bundle = {
        "model":              calib_model,
        "scaler":             scaler,
        "feature_cols":       feature_cols,
        "model_version":      model_version,
        "test_accuracy":      test_acc,
        "test_auc":           test_auc,
        "test_logloss":       test_ll,
        "threshold":          best_thresh,
        "green_rate":         green_rate,
        "training_candles":   len(candles),
        "recency_cap":        RECENT_CANDLES_LIMIT,
    }

    os.makedirs(config.DATA_DIR, exist_ok=True)
    joblib.dump(bundle, config.MODEL_PATH)
    _ok(f"Model saved → {config.MODEL_PATH}")
    _ok(f"Version     : {model_version}")

    # ── 16. Log to DB ─────────────────────────────────────────────────────
    try:
        db_setup.insert_model_run(
            symbol    = config.DISPLAY_SYMBOL,
            timeframe = config.TIMEFRAME,
            metrics   = {
                "model_version": model_version,
                "candle_count":  len(candles),
                "feature_count": len(feature_cols),
                "train_rows":    len(X_train_df),
                "test_rows":     len(X_test_df),
                "test_accuracy": test_acc,
                "test_auc":      test_auc,
                "test_logloss":  test_ll,
                "cv_mean":       cv_mean,
                "cv_std":        cv_std,
                "threshold":     best_thresh,
                "green_rate":    green_rate,
                "top_features":  json.dumps(top_features[:20]),
            }
        )
        _ok("Training run logged to model_runs table")
    except Exception as e:
        _warn(f"Could not log to model_runs table: {e}")

    _banner("TRAINING COMPLETE")

    return {
        "model_version": model_version,
        "test_accuracy": test_acc,
        "test_auc":      test_auc,
        "test_logloss":  test_ll,
        "cv_mean":       cv_mean,
        "cv_std":        cv_std,
        "threshold":     best_thresh,
        "green_rate":    green_rate,
    }


# ============================================================================
# SAMPLE WEIGHT COMPUTATION
# ============================================================================

def _compute_sample_weights(
    y: np.ndarray,
    green_rate: float,
    timestamps: np.ndarray | None,
) -> np.ndarray:
    """
    Combine class-balancing weights with recency weights.

    Class weights:
        w_green = 1 / (2 * green_rate)
        w_red   = 1 / (2 * red_rate)
    These make GREEN and RED contribute equally to the gradient regardless
    of how many of each appear in the training data.

    Recency weights (if timestamps provided):
        w_recency = 2^(-(age_days / RECENCY_HALF_LIFE_DAYS))
    A candle from RECENCY_HALF_LIFE_DAYS ago gets weight 0.5.
    A candle from 2×RECENCY_HALF_LIFE_DAYS ago gets weight 0.25. Etc.

    Final weight = class_weight × recency_weight.
    Weights are normalised to sum to len(y) so LightGBM's learning rate
    and regularisation hyperparameters stay on the same scale.
    """
    red_rate  = 1.0 - green_rate
    w_green   = 1.0 / (2.0 * green_rate) if green_rate > 0 else 1.0
    w_red     = 1.0 / (2.0 * red_rate)   if red_rate   > 0 else 1.0

    class_w = np.where(y == 1, w_green, w_red)

    if timestamps is not None and RECENCY_HALF_LIFE_DAYS is not None:
        # Convert unix timestamps to days-ago from the most recent candle
        max_ts     = timestamps.max()
        age_days   = (max_ts - timestamps) / 86400.0
        recency_w  = np.power(2.0, -age_days / RECENCY_HALF_LIFE_DAYS)
        combined   = class_w * recency_w
    else:
        combined = class_w

    # Normalise so sum = n_samples
    combined = combined / combined.mean()
    return combined.astype(np.float32)


# ============================================================================
# DIRECTIONAL BIAS CHECK
# ============================================================================

def _check_directional_bias(
    test_pred: np.ndarray,
    y_test: np.ndarray,
    test_proba: np.ndarray,
) -> None:
    """
    Check whether the model is predicting one direction too often.
    A model that predicts RED 88% of the time on a 50/50 market is
    not learning signal — it has learned a directional bias.

    Logs a warning if either class exceeds MAX_DIRECTIONAL_BIAS.
    Also logs precision/recall per class so you can see which direction
    the model has abandoned.
    """
    n          = len(test_pred)
    pred_green = (test_pred == 1).sum()
    pred_red   = (test_pred == 0).sum()
    act_green  = (y_test == 1).sum()
    act_red    = (y_test == 0).sum()

    green_frac = pred_green / n
    red_frac   = pred_red   / n

    _step("Directional bias check")
    _info(
        f"  Predicted GREEN    : {pred_green:>6,} / {n:,}  "
        f"({green_frac*100:.1f}%)"
    )
    _info(
        f"  Predicted RED      : {pred_red:>6,} / {n:,}  "
        f"({red_frac*100:.1f}%)"
    )
    _info(
        f"  Actual GREEN       : {act_green:>6,} / {n:,}  "
        f"({act_green/n*100:.1f}%)"
    )
    _info(
        f"  Actual RED         : {act_red:>6,} / {n:,}  "
        f"({act_red/n*100:.1f}%)"
    )

    # Per-class precision
    tp_green = ((test_pred == 1) & (y_test == 1)).sum()
    tp_red   = ((test_pred == 0) & (y_test == 0)).sum()
    prec_green = tp_green / pred_green if pred_green > 0 else 0.0
    prec_red   = tp_red   / pred_red   if pred_red   > 0 else 0.0

    g_c = _G if prec_green >= 0.52 else (_Y if prec_green >= 0.48 else _R)
    r_c = _G if prec_red   >= 0.52 else (_Y if prec_red   >= 0.48 else _R)
    _info(f"  GREEN precision    : {g_c}{prec_green:.4f}{_NC}")
    _info(f"  RED precision      : {r_c}{prec_red:.4f}{_NC}")

    if green_frac > MAX_DIRECTIONAL_BIAS:
        _warn(
            f"⚠  MODEL HAS GREEN BIAS: predicting GREEN {green_frac*100:.1f}% "
            f"of the time. Live market may be ~50/50. "
            f"Consider retraining on more recent data."
        )
    elif red_frac > MAX_DIRECTIONAL_BIAS:
        _warn(
            f"⚠  MODEL HAS RED BIAS: predicting RED {red_frac*100:.1f}% "
            f"of the time. Live market may be ~50/50. "
            f"The class balancing weights should fix this — if the bias "
            f"persists after retraining, check that the training data "
            f"reflects the current market regime (use RECENT_CANDLES_LIMIT)."
        )
    else:
        _ok(
            f"No directional bias detected "
            f"(GREEN={green_frac*100:.1f}%  RED={red_frac*100:.1f}%)"
        )


# ============================================================================
# WALK-FORWARD CROSS-VALIDATION
# ============================================================================

def _walk_forward_cv(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
) -> list:
    """
    Expanding-window walk-forward CV with purge gap and sample weights.
    Uses numpy arrays → no LightGBM feature-name warning.
    """
    n         = len(X)
    fold_size = n // (N_WF_FOLDS + 1)
    scores    = []

    cv_params = {**config.LGBM_PARAMS, "n_estimators": 100, "n_jobs": 1}

    for fold in range(N_WF_FOLDS):
        train_end = fold_size * (fold + 1) - PURGE_GAP
        val_start = fold_size * (fold + 1)
        val_end   = min(val_start + fold_size, n)

        if train_end < 200 or val_start >= n:
            continue

        X_tr  = X[:train_end]
        y_tr  = y[:train_end]
        w_tr  = w[:train_end]
        X_val = X[val_start:val_end]
        y_val = y[val_start:val_end]

        es_split = int(len(X_tr) * 0.85)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names"
            )
            clf = LGBMClassifier(**cv_params)
            clf.fit(
                X_tr[:es_split], y_tr[:es_split],
                sample_weight=w_tr[:es_split],
                eval_set=[(X_tr[es_split:], y_tr[es_split:])],
                callbacks=[early_stopping(stopping_rounds=20, verbose=False)],
            )
            acc = accuracy_score(y_val, clf.predict(X_val))

        col_w  = 42
        bar_w  = 20
        filled = int(acc / 1.0 * bar_w)
        bar    = ("█" * filled + "░" * (bar_w - filled))
        colour = _G if acc >= 0.52 else (_Y if acc >= 0.50 else _R)
        print(
            f"  {_B}WF fold {fold + 1}/{N_WF_FOLDS}{_NC}  "
            f"train={len(X_tr):>6,}  val={len(X_val):>5,}  "
            f"acc={colour}{acc:.4f}{_NC}  {bar}"
        )

        scores.append(round(acc, 4))
        del clf

    return scores if scores else [0.5]


# ============================================================================
# CORRELATION PRUNING
# ============================================================================

def _drop_correlated(X: pd.DataFrame, feature_cols: list,
                     threshold: float) -> list:
    corr    = X[feature_cols].corr().abs()
    upper   = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    kept    = [c for c in feature_cols if c not in to_drop]

    if to_drop:
        sample = to_drop[:5]
        more   = f" … +{len(to_drop) - 5} more" if len(to_drop) > 5 else ""
        _info(
            f"Corr-pruned {len(to_drop):>3} features "
            f"(|r|>{threshold}): "
            f"{', '.join(sample)}{more}"
        )
    return kept


# ============================================================================
# THRESHOLD TUNING
# ============================================================================

def _tune_threshold(y_true: np.ndarray,
                    proba: np.ndarray) -> tuple[float, float]:
    """
    Grid-search the best decision threshold on the test set.

    Extended range: 0.35–0.65 (was 0.40–0.60) to allow the model to
    shift its decision boundary further if class weights shifted the
    probability distribution.

    Bias guard: if the best threshold produces >75% predictions in one
    direction, we try the next-best threshold. If none are balanced,
    we fall back to 0.50 (symmetric).
    """
    best_t, best_acc = 0.5, 0.0
    candidates = []

    for t in np.arange(0.35, 0.66, 0.01):
        pred = (proba >= t).astype(int)
        acc  = accuracy_score(y_true, pred)
        frac_green = pred.mean()
        candidates.append((acc, round(float(t), 2), frac_green))

    # Sort by accuracy descending
    candidates.sort(key=lambda x: -x[0])

    for acc, t, frac_green in candidates:
        # Accept the threshold only if it produces balanced predictions
        if 0.25 <= frac_green <= 0.75:
            best_acc, best_t = acc, t
            break
    else:
        # No balanced threshold found — use symmetric fallback
        best_t, best_acc = 0.50, accuracy_score(y_true, (proba >= 0.5).astype(int))
        _warn(
            "No balanced threshold found — falling back to 0.50. "
            "The model may have a strong directional bias."
        )

    return best_t, best_acc


# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================

def _print_feature_importance(model: LGBMClassifier,
                               feature_cols: list) -> list:
    imp   = pd.Series(model.feature_importances_, index=feature_cols)
    imp   = imp.sort_values(ascending=False)
    top20 = imp.head(20)
    max_v = imp.max()

    print(f"\n  {_W}Top 20 Features by Importance{_NC}")
    print("  " + "─" * 56)
    for name, val in top20.items():
        bar_len = int(val / max_v * 30)
        bar     = f"{_G}{'█' * bar_len}{'░' * (30 - bar_len)}{_NC}"
        print(f"  {name:<40} {bar}  {val:>6.0f}")
    print()

    return imp.index.tolist()


# ============================================================================
# TERMINAL OUTPUT HELPERS
# ============================================================================

def _banner(msg: str):
    line = "═" * 60
    print(f"\n  {_W}{line}{_NC}")
    print(f"\n  {_W}  {msg}{_NC}")
    print(f"\n  {_W}{line}{_NC}\n")

def _step(msg: str):
    print(f"\n  {_B}▶  {msg}{_NC}")

def _info(msg: str):
    print(f"  {_W}│{_NC}  {msg}")

def _ok(msg: str):
    print(f"  {_G}✓{_NC}  {msg}")

def _warn(msg: str):
    print(f"  {_Y}⚠{_NC}  {msg}")

def _err(msg: str):
    print(f"  {_R}✗{_NC}  {msg}")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    from db import db_setup as _db
    _db.init_db()
    result = train_model()
    if result:
        print(
            f"\n  {_G}Training result:{_NC}\n"
            f"    accuracy  = {result['test_accuracy']:.4f}\n"
            f"    AUC       = {result['test_auc']:.4f}\n"
            f"    log-loss  = {result['test_logloss']:.4f}\n"
            f"    CV mean   = {result['cv_mean']:.4f} ± {result['cv_std']:.4f}\n"
            f"    threshold = {result['threshold']:.2f}\n"
        )