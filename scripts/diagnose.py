"""
scripts/diagnose.py  –  Run BEFORE retraining to understand your data.

Checks:
  1. Data continuity (gaps in candle timestamps)
  2. Green/red class balance (broker bias check)
  3. Auto-correlation of log-returns (is there any signal at all?)
  4. Feature leakage check (train features correlated with future returns)
  5. Existing model bundle inspection

Run:  python scripts/diagnose.py
"""

import sys
import os
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from db import db_setup
from model.features import build_features, get_feature_columns


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def separator(title=""):
    width = 60
    if title:
        pad = (width - len(title) - 2) // 2
        print(f"\n{'─'*pad} {title} {'─'*pad}")
    else:
        print("─" * width)


# ---------------------------------------------------------------------------
# 1. Data continuity
# ---------------------------------------------------------------------------

def check_data_continuity(candles):
    separator("DATA CONTINUITY")
    ts = [c["timestamp"] for c in candles]
    ts.sort()
    expected_step = config.TIMEFRAME_SECONDS

    gaps = []
    for i in range(1, len(ts)):
        diff = ts[i] - ts[i-1]
        if diff > expected_step * 1.5:
            gaps.append((ts[i-1], ts[i], diff // expected_step))

    print(f"Total candles  : {len(candles):,}")
    print(f"Date range     : {pd.Timestamp(ts[0],  unit='s', tz='UTC')} "
          f"→ {pd.Timestamp(ts[-1], unit='s', tz='UTC')}")
    print(f"Expected range : {(ts[-1]-ts[0])//expected_step:,} candles")
    print(f"Gaps found     : {len(gaps)}")
    if gaps:
        print(f"Largest gaps (candles missing):")
        for start, end, n in sorted(gaps, key=lambda x: -x[2])[:10]:
            print(f"  {pd.Timestamp(start, unit='s', tz='UTC')}  →  "
                  f"{pd.Timestamp(end,   unit='s', tz='UTC')}  "
                  f"({n:.0f} candles missing)")


# ---------------------------------------------------------------------------
# 2. Class balance
# ---------------------------------------------------------------------------

def check_class_balance(candles):
    separator("CLASS BALANCE")
    closes = [c["close"] for c in candles]
    opens  = [c["open"]  for c in candles]
    green  = sum(1 for o, c in zip(opens, closes) if c > o)
    red    = sum(1 for o, c in zip(opens, closes) if c < o)
    doji   = len(candles) - green - red

    total = len(candles)
    print(f"Green  : {green:,}  ({green/total*100:.1f}%)")
    print(f"Red    : {red:,}  ({red/total*100:.1f}%)")
    print(f"Doji   : {doji:,}  ({doji/total*100:.1f}%)")

    if abs(green/total - 0.5) > 0.05:
        print("⚠ WARNING: significant class imbalance — broker may be "
              "controlling OTC direction.")
    else:
        print("✓ Class balance looks reasonable.")


# ---------------------------------------------------------------------------
# 3. Auto-correlation of log-returns
# ---------------------------------------------------------------------------

def check_autocorrelation(candles):
    separator("LOG-RETURN AUTO-CORRELATION")
    closes = pd.Series([c["close"] for c in candles])
    rets   = np.log(closes / closes.shift(1)).dropna()

    # Clip extreme outliers before stats (bad ticks inflate skew massively)
    ret_std = rets.std()
    rets_clipped = rets.clip(-4 * ret_std, 4 * ret_std)

    print(f"Raw   skew={rets.skew():.1f}  "
          f"(if >10, you have bad-tick outliers in your data)")
    print(f"Clipped (±4σ) stats — mean={rets_clipped.mean():.6f}  "
          f"std={rets_clipped.std():.6f}  skew={rets_clipped.skew():.3f}")
    if rets.skew() > 10:
        print("⚠ WARNING: extreme skew — bad ticks detected. "
              "The new features.py clips these automatically.")
    print()
    print("Lag   | ACF     | p-value   | Signal?")
    print("------+---------+-----------+--------")
    for lag in (1, 2, 3, 5, 10, 20):
        shifted = rets_clipped.shift(lag).dropna()
        aligned = rets_clipped.iloc[lag:]
        r, p    = stats.pearsonr(aligned, shifted)
        sig     = "YES ← exploitable" if p < 0.01 and abs(r) > 0.01 else "no"
        print(f"  {lag:2d}  |  {r:+.4f}  |  {p:.5f}  |  {sig}")

    print()
    # Ljung-Box test
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(rets_clipped, lags=[10], return_df=True)
    lb_p = lb["lb_pvalue"].values[0]
    if lb_p < 0.05:
        print(f"Ljung-Box(10): p={lb_p:.5f} — returns are NOT purely random "
              f"(some structure exists to learn)")
    else:
        print(f"Ljung-Box(10): p={lb_p:.5f} — returns appear RANDOM "
              f"(very hard to predict)")


# ---------------------------------------------------------------------------
# 4. Feature leakage scan
# ---------------------------------------------------------------------------

def check_feature_leakage(candles):
    separator("FEATURE LEAKAGE SCAN")
    print("Building features (this may take a moment)...")
    df = build_features(candles[-10_000:] if len(candles) > 10_000 else candles)
    if df.empty:
        print("Feature build returned empty DataFrame — cannot check.")
        return

    feat_cols  = get_feature_columns(df)
    df_clean   = df.dropna(subset=feat_cols + ["target"])
    target     = df_clean["target"]
    future_ret = df_clean["close"].pct_change(-1)   # actual future return

    print(f"Checking {len(feat_cols)} features for spurious correlation "
          f"with FUTURE returns...")
    print()
    print(f"{'Feature':<35} {'r with future_ret':>18}  {'suspicious?':>12}")
    print("-" * 70)

    suspicious = []
    for col in feat_cols:
        try:
            r, p = stats.pearsonr(df_clean[col].fillna(0), future_ret.fillna(0))
            susp = abs(r) > 0.10 and p < 0.001
            if susp:
                suspicious.append((col, r, p))
            if susp or abs(r) > 0.05:
                flag = "⚠ SUSPICIOUS" if susp else ""
                print(f"  {col:<33}  {r:+.4f}  (p={p:.4f})  {flag}")
        except Exception:
            pass

    if suspicious:
        print(f"\n⚠ {len(suspicious)} features look suspicious (|r|>0.10, p<0.001).")
        print("  These may be leaking future data. Review their definitions.")
    else:
        print("\n✓ No obvious feature leakage detected.")


# ---------------------------------------------------------------------------
# 5. Existing model inspection
# ---------------------------------------------------------------------------

def inspect_model_bundle():
    separator("MODEL BUNDLE")
    if not os.path.exists(config.MODEL_PATH):
        print("No model bundle found at", config.MODEL_PATH)
        return

    import joblib
    bundle = joblib.load(config.MODEL_PATH)
    print(f"Version        : {bundle.get('model_version', 'unknown')}")
    print(f"Test accuracy  : {bundle.get('test_accuracy', '?'):.4f}")
    print(f"Test AUC       : {bundle.get('test_auc', '?'):.4f}")
    print(f"Threshold      : {bundle.get('threshold', 0.5):.4f}")
    print(f"Green rate     : {bundle.get('green_rate', '?')}")
    print(f"Feature count  : {len(bundle.get('feature_cols', []))}")

    acc = bundle.get("test_accuracy", 0)
    if acc < 0.48:
        print("\n⚠ Test accuracy below 48% — model is WORSE than random!")
        print("  The most likely causes:")
        print("  1. Feature leakage was the only 'signal' (now removed)")
        print("  2. OTC synthetic feed has no learnable pattern")
        print("  3. Calibration inverted the probabilities")
    elif acc < 0.53:
        print("\n~ Accuracy marginally above random (expected range for OTC data)")
    else:
        print(f"\n✓ Accuracy {acc:.2%} — model shows some genuine signal")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    db_setup.init_db()

    print("Loading candles from DB...")
    candles = db_setup.get_all_candles_for_training(
        config.DISPLAY_SYMBOL, config.TIMEFRAME
    )

    if not candles:
        print("No candles in DB. Cannot diagnose.")
        sys.exit(1)

    check_data_continuity(candles)
    check_class_balance(candles)

    try:
        check_autocorrelation(candles)
    except ImportError:
        print("[autocorr] statsmodels not installed — skipping Ljung-Box. "
              "Install with: pip install statsmodels")

    check_feature_leakage(candles)
    inspect_model_bundle()

    separator()
    print("\nDiagnosis complete.")
    print("Next steps:")
    print("  1. If Ljung-Box p < 0.05 → some signal exists, retrain with new code")
    print("  2. If green/red is skewed → broker is biasing the OTC feed")
    print("  3. If suspicious features found → they may be leaking future data")
    print("  4. If model accuracy < 48% after retraining → OTC feed is not learnable")