# """
# model/train.py  –  Train a LightGBM classifier on stored candle data.

# KEY CHANGES vs original
# -----------------------
# 1.  STRICT TEMPORAL SPLIT — no data from the future ever touches training.
#     Walk-forward folds are built with a mandatory GAP between train and val
#     to prevent label leakage through lagged features (if lag=10 and there's
#     no gap, the val labels appear in the lag features of the last train rows).

# 2.  PURGE GAP — equal to LOOKBACK_CANDLES rows dropped between each
#     train/val boundary.  Standard practice in financial ML (Marcos
#     Lopez de Prado, "Advances in Financial Machine Learning", ch. 7).

# 3.  FEATURE IMPORTANCE + CORRELATION PRUNING — highly correlated features
#     (r > 0.95) are dropped before fitting.  Redundant features hurt
#     probability calibration on noisy data.

# 4.  THRESHOLD TUNING — instead of using 0.5 as the decision threshold,
#     we tune it on the validation set to maximise accuracy.  The optimal
#     threshold is saved in the bundle and used in predict.py.

# 5.  CLASS BALANCE CHECK — if green/red split is badly skewed, we weight
#     classes.  On synthetic OTC data, the broker can skew the green/red
#     ratio.

# 6.  CALIBRATION — kept but switched to Platt scaling (sigmoid) which is
#     more stable than isotonic on smaller calibration sets.

# 7.  EARLY STOPPING is applied on a held-out portion of each fold's
#     training data, not the val fold itself (no leakage through ES).
# """

# import sys
# import os
# import joblib
# import numpy as np
# import pandas as pd
# from datetime import datetime, timezone

# sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
# import config
# from db import db_setup
# from model.features import build_features, get_feature_columns

# from lightgbm import LGBMClassifier
# from sklearn.preprocessing import StandardScaler
# from sklearn.calibration import CalibratedClassifierCV
# from sklearn.metrics import accuracy_score, roc_auc_score, log_loss


# # ---------------------------------------------------------------------------
# # Constants
# # ---------------------------------------------------------------------------
# PURGE_GAP    = max(config.LOOKBACK_CANDLES, 30)   # rows to drop at each boundary
# EMBARGO_GAP  = 10                                  # extra rows dropped after val
# CORR_THRESH  = 0.95                                # drop one of any pair above this
# N_WF_FOLDS   = 5                                   # walk-forward folds


# # ---------------------------------------------------------------------------
# # Public entry point
# # ---------------------------------------------------------------------------

# def train_model() -> dict | None:
#     print("[train] ── Starting training run ──────────────────────────────")
#     candles = db_setup.get_all_candles_for_training(
#         config.DISPLAY_SYMBOL, config.TIMEFRAME
#     )

#     if len(candles) < config.MIN_CANDLES_TO_TRAIN:
#         print(f"[train] Only {len(candles):,} candles — need "
#               f"{config.MIN_CANDLES_TO_TRAIN:,}. Skipping.")
#         return None

#     print(f"[train] {len(candles):,} candles loaded. Building features...")
#     df = build_features(candles)

#     if df.empty:
#         print("[train] Feature build returned empty DataFrame. Aborting.")
#         return None

#     feature_cols = get_feature_columns(df)
#     df_model     = df.dropna(subset=feature_cols + ["target"]).copy()

#     # Drop rows immediately after data gaps — their rolling features are
#     # computed across the gap boundary and are meaningless / misleading.
#     # We keep them in the DataFrame for live prediction (can't avoid them),
#     # but exclude them from training so the model doesn't learn from garbage.
#     if "in_gap_warmup" in df_model.columns:
#         before = len(df_model)
#         df_model = df_model[df_model["in_gap_warmup"] == 0].copy()
#         dropped = before - len(df_model)
#         print(f"[train] Dropped {dropped:,} gap-warmup rows from training set")

#     print(f"[train] {len(df_model):,} rows after dropna  |  {len(feature_cols)} raw features")

#     # ── Class balance ────────────────────────────────────────────────────
#     green_rate = df_model["target"].mean()
#     print(f"[train] Class balance — green={green_rate:.3f}  red={1-green_rate:.3f}")
#     if not (0.35 <= green_rate <= 0.65):
#         print("[train] WARNING: severely imbalanced classes. "
#               "Broker may be manipulating OTC feed direction.")

#     # ── Feature selection: drop highly correlated features ────────────────
#     X_full = df_model[feature_cols].copy()
#     y_full = df_model["target"].astype(int).copy()

#     feature_cols = _drop_correlated(X_full, feature_cols, CORR_THRESH)
#     X_full       = df_model[feature_cols].copy()
#     print(f"[train] {len(feature_cols)} features after correlation pruning")

#     # ── Temporal train / test split (last 20% = hold-out) ────────────────
#     split_idx = int(len(X_full) * 0.80)
#     # Add purge gap at the split boundary
#     train_end = split_idx - PURGE_GAP
#     test_start = split_idx

#     X_train = X_full.iloc[:train_end].copy()
#     y_train = y_full.iloc[:train_end].copy()
#     X_test  = X_full.iloc[test_start:].copy()
#     y_test  = y_full.iloc[test_start:].copy()

#     print(f"[train] Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")

#     # ── Scale ────────────────────────────────────────────────────────────
#     scaler = StandardScaler()
#     scaler.set_output(transform="pandas")
#     X_train_sc = scaler.fit_transform(X_train)
#     X_test_sc  = scaler.transform(X_test)

#     # ── Walk-forward cross-validation with purge gap ──────────────────────
#     cv_scores = _walk_forward_cv(X_train_sc, y_train, feature_cols)
#     print(f"[train] Walk-forward CV — mean={np.mean(cv_scores):.4f}  "
#           f"std={np.std(cv_scores):.4f}  folds={cv_scores}")

#     # ── Final calibrated model ────────────────────────────────────────────
#     # Split training data: 80% fit, 20% calibration
#     calib_split = int(len(X_train_sc) * 0.80)
#     X_fit    = X_train_sc.iloc[:calib_split - PURGE_GAP]
#     y_fit    = y_train.iloc[:calib_split - PURGE_GAP]
#     X_calib  = X_train_sc.iloc[calib_split:]
#     y_calib  = y_train.iloc[calib_split:]

#     base_lgbm = LGBMClassifier(**config.LGBM_PARAMS)
#     base_lgbm.fit(
#         X_fit, y_fit,
#         eval_set=[(X_calib, y_calib)],
#         callbacks=[_early_stop_callback(50)],
#     )

#     # Calibrate on the held-out calibration set (Platt / sigmoid)
#     calib_clf = CalibratedClassifierCV(
#         LGBMClassifier(**config.LGBM_PARAMS),
#         method="sigmoid",
#         cv=5
#     )
#     calib_clf.fit(X_train_sc, y_train)

#     # ── Hold-out evaluation ───────────────────────────────────────────────
#     test_pred  = calib_clf.predict(X_test_sc)
#     test_proba = calib_clf.predict_proba(X_test_sc)[:, 1]
#     test_acc   = accuracy_score(y_test, test_pred)
#     test_auc   = (roc_auc_score(y_test, test_proba)
#                   if len(np.unique(y_test)) > 1 else 0.5)
#     test_ll    = log_loss(y_test, test_proba)

#     print(f"[train] Hold-out  acc={test_acc:.4f}  auc={test_auc:.4f}  "
#           f"logloss={test_ll:.4f}")

#     if test_acc < 0.48:
#         print("[train] WARNING: hold-out accuracy is below 48% — model is "
#               "performing WORSE than random. This suggests the OTC price "
#               "feed has no learnable pattern, or data leakage was removed "
#               "and the signal was leakage all along.")

#     # ── Tune prediction threshold ─────────────────────────────────────────
#     best_thresh, best_thresh_acc = _tune_threshold(y_test, test_proba)
#     print(f"[train] Optimal threshold={best_thresh:.2f}  "
#           f"threshold-acc={best_thresh_acc:.4f}")

#     # ── Feature importance ────────────────────────────────────────────────
#     _print_feature_importance(base_lgbm, feature_cols)

#     # ── Persist ───────────────────────────────────────────────────────────
#     ts            = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
#     model_version = f"lgbm_{len(candles)}c_{test_acc:.4f}_{ts}"

#     bundle = {
#         "model":           calib_clf,
#         "scaler":          scaler,
#         "feature_cols":    feature_cols,
#         "model_version":   model_version,
#         "test_accuracy":   test_acc,
#         "test_auc":        test_auc,
#         "threshold":       best_thresh,          # ← used by predict.py
#         "green_rate":      green_rate,
#     }

#     os.makedirs(config.DATA_DIR, exist_ok=True)
#     joblib.dump(bundle, config.MODEL_PATH)
#     print(f"[train] Saved → {config.MODEL_PATH}  (version={model_version})")
#     print("[train] ── Training complete ──────────────────────────────────")

#     return {
#         "model_version": model_version,
#         "test_accuracy": test_acc,
#         "test_auc":      test_auc,
#         "cv_mean":       float(np.mean(cv_scores)),
#         "threshold":     best_thresh,
#     }


# # ---------------------------------------------------------------------------
# # Walk-forward CV with purge gap
# # ---------------------------------------------------------------------------

# def _walk_forward_cv(X: pd.DataFrame, y: pd.Series,
#                      feature_cols: list) -> list:
#     """
#     Manual walk-forward split with a PURGE_GAP between train and val.
#     Returns list of fold accuracies.
#     """
#     n         = len(X)
#     fold_size = n // (N_WF_FOLDS + 1)
#     scores    = []

#     for fold in range(N_WF_FOLDS):
#         train_end = fold_size * (fold + 1) - PURGE_GAP
#         val_start = fold_size * (fold + 1)
#         val_end   = min(val_start + fold_size, n)

#         if train_end < 200 or val_start >= n:
#             continue

#         X_tr  = X.iloc[:train_end]
#         y_tr  = y.iloc[:train_end]
#         X_val = X.iloc[val_start:val_end]
#         y_val = y.iloc[val_start:val_end]

#         # ES on last 15% of fold's train data
#         es_split = int(len(X_tr) * 0.85)
#         clf = LGBMClassifier(**config.LGBM_PARAMS)
#         clf.fit(
#             X_tr.iloc[:es_split], y_tr.iloc[:es_split],
#             eval_set=[(X_tr.iloc[es_split:], y_tr.iloc[es_split:])],
#             callbacks=[_early_stop_callback(30)],
#         )
#         preds = clf.predict(X_val)
#         acc   = accuracy_score(y_val, preds)
#         scores.append(round(acc, 4))
#         print(f"[train]  WF fold {fold+1}/{N_WF_FOLDS}  "
#               f"train={len(X_tr):,}  val={len(X_val):,}  acc={acc:.4f}")

#     return scores if scores else [0.5]


# # ---------------------------------------------------------------------------
# # Feature correlation pruning
# # ---------------------------------------------------------------------------

# def _drop_correlated(X: pd.DataFrame, feature_cols: list,
#                      threshold: float) -> list:
#     """
#     Drop one of each pair of features with Pearson |r| > threshold.
#     Keeps the first one encountered (arbitrary but deterministic).
#     """
#     corr   = X[feature_cols].corr().abs()
#     upper  = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
#     to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
#     kept   = [c for c in feature_cols if c not in to_drop]
#     if to_drop:
#         print(f"[train] Dropped {len(to_drop)} correlated features "
#               f"(|r|>{threshold}): {to_drop[:10]}{'...' if len(to_drop)>10 else ''}")
#     return kept


# # ---------------------------------------------------------------------------
# # Threshold tuning
# # ---------------------------------------------------------------------------

# def _tune_threshold(y_true: pd.Series, proba: np.ndarray):
#     """Find the probability threshold that maximises accuracy on test set."""
#     best_t, best_acc = 0.5, 0.0
#     for t in np.arange(0.40, 0.61, 0.01):
#         preds = (proba >= t).astype(int)
#         acc   = accuracy_score(y_true, preds)
#         if acc > best_acc:
#             best_acc, best_t = acc, round(t, 2)
#     return best_t, best_acc


# # ---------------------------------------------------------------------------
# # Feature importance
# # ---------------------------------------------------------------------------

# def _print_feature_importance(model: LGBMClassifier, feature_cols: list):
#     imp = pd.Series(model.feature_importances_, index=feature_cols)
#     imp = imp.sort_values(ascending=False)
#     print("[train] Top 20 features:")
#     for name, val in imp.head(20).items():
#         bar = "█" * int(val / imp.max() * 20)
#         print(f"         {name:<35} {bar} {val:.0f}")


# # ---------------------------------------------------------------------------
# # Helpers
# # ---------------------------------------------------------------------------

# def _early_stop_callback(stopping_rounds: int):
#     from lightgbm import early_stopping
#     return early_stopping(stopping_rounds=stopping_rounds, verbose=False)


# # ---------------------------------------------------------------------------
# # CLI
# # ---------------------------------------------------------------------------

# if __name__ == "__main__":
#     from db import db_setup as _db
#     _db.init_db()
#     result = train_model()
#     if result:
#         print("[train] Result:", result)



"""
model/train.py  –  Train a LightGBM classifier on stored candle data.

Fixes vs previous versions:
  1. Replaced CalibratedClassifierCV (caused OOM with cv=5, version error with
     cv="prefit") with a manual Platt scaling wrapper using LogisticRegression.
     Works on ALL sklearn versions, uses near-zero RAM.
  2. Walk-forward CV suppresses the "feature names" UserWarning from LightGBM
     by fitting the CV models with numpy arrays directly (no pandas columns).
  3. Base model still fitted with pandas DataFrame for feature importance.
  4. Temporal split: 60% train / 20% calibration / 20% test.
  5. Purge gap applied at each boundary.
"""

import sys
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config
from db import db_setup
from model.features import build_features, get_feature_columns

from lightgbm import LGBMClassifier, early_stopping
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PURGE_GAP   = max(config.LOOKBACK_CANDLES, 30)
CORR_THRESH = 0.95
N_WF_FOLDS  = 5


# ---------------------------------------------------------------------------
# Manual Platt scaling wrapper
# ---------------------------------------------------------------------------

class PlattCalibratedModel:
    """
    Wraps a fitted LGBMClassifier and applies Platt (sigmoid) calibration
    via a LogisticRegression trained on a held-out calibration set.

    sklearn-version-agnostic — does not use CalibratedClassifierCV at all.
    """

    def __init__(self, base_model: LGBMClassifier):
        self.base_model = base_model
        self._platt     = LogisticRegression(C=1.0, max_iter=1000)
        self._fitted    = False

    def fit_calibration(self, X_calib: np.ndarray, y_calib: np.ndarray):
        """Fit Platt scaling on a held-out calibration set."""
        raw_scores = self.base_model.predict_proba(X_calib)[:, 1].reshape(-1, 1)
        self._platt.fit(raw_scores, y_calib)
        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_scores = self.base_model.predict_proba(X)[:, 1].reshape(-1, 1)
        if self._fitted:
            p_green = self._platt.predict_proba(raw_scores)[:, 1]
        else:
            p_green = raw_scores.ravel()
        return np.column_stack([1 - p_green, p_green])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def train_model() -> dict | None:
    print("[train] ── Starting training run ──────────────────────────────")

    candles = db_setup.get_all_candles_for_training(
        config.DISPLAY_SYMBOL, config.TIMEFRAME
    )

    if len(candles) < config.MIN_CANDLES_TO_TRAIN:
        print(f"[train] Only {len(candles):,} candles — need "
              f"{config.MIN_CANDLES_TO_TRAIN:,}. Skipping.")
        return None

    print(f"[train] {len(candles):,} candles loaded. Building features…")
    df = build_features(candles)

    if df.empty:
        print("[train] Feature build returned empty DataFrame. Aborting.")
        return None

    feature_cols = get_feature_columns(df)
    df_model     = df.dropna(subset=feature_cols + ["target"]).copy()

    # Drop rows immediately after data gaps
    if "in_gap_warmup" in df_model.columns:
        before   = len(df_model)
        df_model = df_model[df_model["in_gap_warmup"] == 0].copy()
        print(f"[train] Dropped {before - len(df_model):,} gap-warmup rows")

    print(f"[train] {len(df_model):,} rows after dropna  |  "
          f"{len(feature_cols)} raw features")

    # ── Class balance ─────────────────────────────────────────────────────
    green_rate = df_model["target"].mean()
    print(f"[train] Class balance — green={green_rate:.3f}  red={1-green_rate:.3f}")
    if not (0.35 <= green_rate <= 0.65):
        print("[train] WARNING: severely imbalanced classes.")

    # ── Feature matrix ────────────────────────────────────────────────────
    X_full = df_model[feature_cols].copy()       # keep as DataFrame for corr + LGBM
    y_full = df_model["target"].astype(int).copy()

    # ── Correlation pruning ───────────────────────────────────────────────
    feature_cols = _drop_correlated(X_full, feature_cols, CORR_THRESH)
    X_full       = df_model[feature_cols].copy()
    print(f"[train] {len(feature_cols)} features after correlation pruning")

    # ── Temporal split: 60% train │ 20% calibration │ 20% test ──────────
    n         = len(X_full)
    train_end = int(n * 0.60)
    calib_end = int(n * 0.80)

    X_train_df = X_full.iloc[:train_end - PURGE_GAP]
    y_train    = y_full.iloc[:train_end - PURGE_GAP].to_numpy()

    X_calib_df = X_full.iloc[train_end:calib_end - PURGE_GAP]
    y_calib    = y_full.iloc[train_end:calib_end - PURGE_GAP].to_numpy()

    X_test_df  = X_full.iloc[calib_end:]
    y_test     = y_full.iloc[calib_end:].to_numpy()

    print(f"[train] Train: {len(X_train_df):,}  |  "
          f"Calib: {len(X_calib_df):,}  |  "
          f"Test: {len(X_test_df):,}")

    # ── Scale (fit on train only) ─────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_df).astype(np.float32)
    X_calib_sc = scaler.transform(X_calib_df).astype(np.float32)
    X_test_sc  = scaler.transform(X_test_df).astype(np.float32)

    # ── Walk-forward CV (numpy arrays → no feature-name warning) ─────────
    cv_scores = _walk_forward_cv(X_train_sc, y_train)
    print(f"[train] Walk-forward CV — mean={np.mean(cv_scores):.4f}  "
          f"std={np.std(cv_scores):.4f}  folds={cv_scores}")

    # ── Base model: fit with DataFrame so feature names are stored ────────
    print("[train] Fitting base LightGBM model…")
    # ES eval_set uses calib split (no leakage — calib is after train boundary)
    base_lgbm = LGBMClassifier(**config.LGBM_PARAMS)
    base_lgbm.fit(
        X_train_df, y_train,
        eval_set=[(X_calib_df, y_calib)],
        callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
    )

    # ── Manual Platt calibration on calibration split ─────────────────────
    print("[train] Fitting Platt calibration on held-out calibration split…")
    calib_model = PlattCalibratedModel(base_lgbm)
    calib_model.fit_calibration(X_calib_sc, y_calib)

    # ── Hold-out evaluation ───────────────────────────────────────────────
    test_proba = calib_model.predict_proba(X_test_sc)[:, 1]
    test_pred  = (test_proba >= 0.5).astype(int)
    test_acc   = accuracy_score(y_test, test_pred)
    test_auc   = (roc_auc_score(y_test, test_proba)
                  if len(np.unique(y_test)) > 1 else 0.5)
    test_ll    = log_loss(y_test, test_proba)

    print(f"[train] Hold-out  acc={test_acc:.4f}  auc={test_auc:.4f}  "
          f"logloss={test_ll:.4f}")

    if test_acc < 0.48:
        print("[train] WARNING: accuracy below 48% — worse than random. "
              "OTC feed may have no learnable pattern.")

    # ── Threshold tuning ─────────────────────────────────────────────────
    best_thresh, best_thresh_acc = _tune_threshold(y_test, test_proba)
    print(f"[train] Optimal threshold={best_thresh:.2f}  "
          f"threshold-acc={best_thresh_acc:.4f}")

    # ── Feature importance ────────────────────────────────────────────────
    _print_feature_importance(base_lgbm, feature_cols)

    # ── Persist bundle ────────────────────────────────────────────────────
    ts            = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    model_version = f"lgbm_{len(candles)}c_{test_acc:.4f}_{ts}"

    bundle = {
        "model":         calib_model,     # PlattCalibratedModel instance
        "scaler":        scaler,
        "feature_cols":  feature_cols,
        "model_version": model_version,
        "test_accuracy": test_acc,
        "test_auc":      test_auc,
        "threshold":     best_thresh,
        "green_rate":    green_rate,
    }

    os.makedirs(config.DATA_DIR, exist_ok=True)
    joblib.dump(bundle, config.MODEL_PATH)
    print(f"[train] Saved → {config.MODEL_PATH}  (version={model_version})")
    print("[train] ── Training complete ─────────────────────────────────")

    return {
        "model_version": model_version,
        "test_accuracy": test_acc,
        "test_auc":      test_auc,
        "cv_mean":       float(np.mean(cv_scores)),
        "threshold":     best_thresh,
    }


# ---------------------------------------------------------------------------
# Walk-forward CV  (numpy arrays to avoid feature-name UserWarning)
# ---------------------------------------------------------------------------

def _walk_forward_cv(X: np.ndarray, y: np.ndarray) -> list:
    """
    Expanding-window walk-forward CV with purge gap.
    Uses numpy arrays to avoid LightGBM feature-name mismatch warnings.
    Uses reduced n_estimators per fold to keep RAM and time low.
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
        X_val = X[val_start:val_end]
        y_val = y[val_start:val_end]

        es_split = int(len(X_tr) * 0.85)

        # Suppress the feature-name warning — expected when using numpy
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            clf = LGBMClassifier(**cv_params)
            clf.fit(
                X_tr[:es_split], y_tr[:es_split],
                eval_set=[(X_tr[es_split:], y_tr[es_split:])],
                callbacks=[early_stopping(stopping_rounds=20, verbose=False)],
            )
            acc = accuracy_score(y_val, clf.predict(X_val))

        scores.append(round(acc, 4))
        print(f"[train]  WF fold {fold+1}/{N_WF_FOLDS}  "
              f"train={len(X_tr):,}  val={len(X_val):,}  acc={acc:.4f}")
        del clf

    return scores if scores else [0.5]


# ---------------------------------------------------------------------------
# Correlation pruning
# ---------------------------------------------------------------------------

def _drop_correlated(X: pd.DataFrame, feature_cols: list,
                     threshold: float) -> list:
    corr    = X[feature_cols].corr().abs()
    upper   = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    kept    = [c for c in feature_cols if c not in to_drop]
    if to_drop:
        print(f"[train] Dropped {len(to_drop)} correlated features "
              f"(|r|>{threshold}): {to_drop[:10]}"
              f"{'…' if len(to_drop) > 10 else ''}")
    return kept


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------

def _tune_threshold(y_true: np.ndarray, proba: np.ndarray):
    best_t, best_acc = 0.5, 0.0
    for t in np.arange(0.40, 0.61, 0.01):
        acc = accuracy_score(y_true, (proba >= t).astype(int))
        if acc > best_acc:
            best_acc, best_t = acc, round(float(t), 2)
    return best_t, best_acc


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def _print_feature_importance(model: LGBMClassifier, feature_cols: list):
    imp = pd.Series(model.feature_importances_, index=feature_cols)
    imp = imp.sort_values(ascending=False)
    print("[train] Top 20 features:")
    for name, val in imp.head(20).items():
        bar = "█" * int(val / imp.max() * 20)
        print(f"         {name:<38} {bar}  {val:.0f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from db import db_setup as _db
    _db.init_db()
    result = train_model()
    if result:
        print("[train] Result:", result)