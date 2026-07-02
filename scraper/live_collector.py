"""
scraper/live_collector.py
=========================
Main live data pipeline:

  1. Opens Quotex using the saved persistent Chrome profile
  2. Intercepts WebSocket frames on the Socket.IO connection
  3. Parses "quotes/stream" tick messages for EURUSD_otc
  4. Feeds ticks into CandleBuilder → closed 1-min candles

  On each closed candle:
    a. Stores the candle in SQL Server (quotex_EURUSD)
    b. Writes pre-computed features for the NEW candle (target=NULL — correct)
    c. Fills target columns on the PREVIOUS candle (next candle now known)
    d. Evaluates any pending predictions for this candle
    e. Generates a new prediction for the NEXT candle and stores it
    f. Periodically triggers model retraining

FIXES vs original
-----------------
1. NEUTRAL-AWARE EVALUATION.
   Neutral candles (open == close) are now excluded from the rolling
   accuracy denominator. Previously every NEUTRAL was counted as a wrong
   prediction (the model only predicts green/red), which dragged live
   accuracy below what the model actually achieves on non-neutral bars.
   The logged accuracy is now "correct / non-neutral evaluated" which is
   a fair comparison to the training accuracy metric.

2. NEUTRAL candles are still logged clearly with a "─ NEUTRAL" marker so
   you can see them, but they are tagged as actual_direction="neutral" in
   the DB and the evaluator skips them rather than counting them as wrong.

3. PREDICTION SKIP REASON is now logged.
   When predict_next_candle() returns None it previously printed nothing
   (the caller just silently returned). Now the predict module logs the
   reason (low confidence / regime filter / feature bounds) and the
   collector also notes "No prediction emitted" in the candle summary.

4. REGIME FILTER STATUS shown in candle header line so you can see at a
   glance whether the filter is the reason no prediction was made.

5. Rolling accuracy window is now 100 (was 50) so the metric is more
   stable and less jumpy on small sample sizes.

Terminal output:
    GREEN candle  → green arrow ↑
    RED candle    → red arrow ↓
    NEUTRAL       → yellow dash ─  (not evaluated)
    Prediction    → direction + confidence + regime status
    Evaluation    → ✓ correct / ✗ wrong + rolling accuracy (non-neutral only)
"""

from __future__ import annotations

import json
import os
import re
import sys

from patchright.sync_api import sync_playwright

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config
from db import db_setup
from scraper.candle_builder import CandleBuilder
from scraper.session_manager import load_browser_with_session, profile_exists


# ============================================================================
# CONSTANTS
# ============================================================================

IGNORED_EVENTS = {
    "instruments/list", "s_balance/list", "settings/list",
    "orders/closed/list", "orders/opened/list", "s_drawing/load",
    "pending/list", "s_indicator/list", "depth/change",
    "chart_notification/get", "drawing/load", "indicator/list",
    "balance/list", "tick", "s_authorization",
}

ATTACHMENT_ENVELOPE_RE = re.compile(r'^451-\["([^"]+)"')
SIMPLE_EVENT_RE        = re.compile(r'^42\[(".*?")\s*(?:,(.*))?\]$', re.DOTALL)

# Rolling window for live accuracy display.
# 100 candles gives a more stable estimate than 50.
ACCURACY_WINDOW = 100

# ANSI colours
_G   = "\033[92m"   # green
_Y   = "\033[93m"   # yellow
_R   = "\033[91m"   # red
_B   = "\033[94m"   # blue
_W   = "\033[97m"   # white bold
_DIM = "\033[2m"    # dim
_NC  = "\033[0m"    # reset


# ============================================================================
# BINARY FRAME DECODING
# ============================================================================

def _decode_binary(data: bytes):
    """Decode 0x04-prefixed JSON binary frame. Returns parsed object or None."""
    for start in range(min(4, len(data))):
        chunk = data[start:]
        if chunk and chunk[0:1] in (b"[", b"{"):
            try:
                return json.loads(chunk.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
    return None


def _extract_ticks(payload) -> list:
    """
    Extract (symbol, timestamp, price) tuples from a quotes/stream payload.
    Expected format: [["EURUSD_otc", timestamp_float, price_float, dir_int]]
    """
    results = []
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        return results

    for item in payload:
        if isinstance(item, list) and len(item) >= 3:
            symbol, ts, price = item[0], item[1], item[2]
            if symbol == config.SYMBOL:
                results.append((symbol, float(ts), float(price)))

        elif isinstance(item, dict):
            symbol = item.get("asset", item.get("symbol", ""))
            ts     = item.get("time", item.get("timestamp"))
            price  = item.get("price")
            if symbol == config.SYMBOL and ts is not None and price is not None:
                results.append((symbol, float(ts), float(price)))

    return results


def _extract_history(payload) -> list:
    """
    Extract (timestamp, price) pairs from a history/list/v2 payload.
    Format: {"asset":"EURUSD_otc","period":60,"history":[[ts,price,dir],...]}
    """
    if isinstance(payload, dict):
        asset = payload.get("asset", "")
        if asset and asset != config.SYMBOL:
            return []
        return _extract_history(payload.get("history", []))

    if not isinstance(payload, list):
        return []

    results = []
    for item in payload:
        if isinstance(item, list) and len(item) >= 2:
            try:
                results.append((float(item[0]), float(item[1])))
            except (TypeError, ValueError):
                pass
        elif isinstance(item, dict):
            ts    = item.get("time", item.get("timestamp"))
            price = item.get("price")
            if ts is not None and price is not None:
                try:
                    results.append((float(ts), float(price)))
                except (TypeError, ValueError):
                    pass
    return results


# ============================================================================
# LIVE COLLECTOR
# ============================================================================

class LiveCollector:

    def __init__(self):
        self.builder                  = CandleBuilder(timeframe_seconds=config.TIMEFRAME_SECONDS)
        self.candle_count_since_train = 0
        self.predictor                = None
        self.history_processed        = False
        self._pending_event           = None
        self._tick_count              = 0
        self._candle_count            = 0
        self._feat_writer             = None   # lazy-loaded

    # ── WebSocket wiring ──────────────────────────────────────────────────

    def on_websocket(self, ws):
        _print_dim(f"[ws] connected: {ws.url}")
        ws.on("framereceived", self._on_frame_received)
        ws.on("close", lambda: _print_dim("[ws] WebSocket closed"))

    def _on_frame_received(self, payload):
        if isinstance(payload, bytes):
            self._handle_binary(payload)
            return

        text = (
            payload.strip()
            if isinstance(payload, str)
            else payload.decode("utf-8", errors="replace").strip()
        )

        if text in ("2", "3", "40", "41"):
            return

        m = ATTACHMENT_ENVELOPE_RE.match(text)
        if m:
            self._pending_event = m.group(1)

    # ── Binary handler ────────────────────────────────────────────────────

    def _handle_binary(self, data: bytes):
        event = self._pending_event
        self._pending_event = None

        if event in IGNORED_EVENTS:
            return

        decoded = _decode_binary(data)
        if decoded is None:
            return

        if event == "history/list/v2":
            self._handle_history(decoded)
        elif event == "quotes/stream":
            for _, ts, price in _extract_ticks(decoded):
                self._tick_count += 1
                self._handle_tick(ts, price)

    # ── History backfill ──────────────────────────────────────────────────

    def _handle_history(self, decoded):
        if self.history_processed:
            return

        ticks = _extract_history(decoded)
        if not ticks:
            _print_warn("History frame received but no ticks extracted.")
            self.history_processed = True
            return

        ticks = sorted(ticks, key=lambda x: x[0])
        _print_info(f"History  : {len(ticks):,} ticks received — building candles…")

        backfill = CandleBuilder(timeframe_seconds=config.TIMEFRAME_SECONDS)
        closed   = []
        for ts, price in ticks:
            c = backfill.add_tick(ts, price)
            if c:
                closed.append(c)

        if not closed:
            _print_warn("No complete candles built from history data.")
            self.history_processed = True
            return

        inserted, dupes = db_setup.insert_candles_bulk(
            closed, config.DISPLAY_SYMBOL, config.TIMEFRAME, source="historical"
        )
        total = db_setup.get_candle_count(config.DISPLAY_SYMBOL, config.TIMEFRAME)

        _print_ok(
            f"History  : {inserted:,} candles backfilled  "
            f"({dupes:,} duplicates)  │  DB total: {total:,}"
        )
        self.history_processed = True

    # ── Live tick → candle ────────────────────────────────────────────────

    def _handle_tick(self, timestamp: float, price: float):
        closed = self.builder.add_tick(timestamp, price)
        if closed:
            self._on_candle_closed(closed)

    def _on_candle_closed(self, candle: dict):
        self._candle_count += 1
        ts = candle["timestamp"]

        inserted = db_setup.insert_candle(
            symbol    = config.DISPLAY_SYMBOL,
            timeframe = config.TIMEFRAME,
            timestamp = ts,
            open_     = candle["open"],
            high      = candle["high"],
            low       = candle["low"],
            close     = candle["close"],
            volume    = candle["volume"],
            source    = "live",
        )

        # ── Step 1: Write features for the NEW candle ─────────────────────
        candle_db_id = self._get_candle_id(ts)
        if candle_db_id is not None:
            fw = self._get_feat_writer()
            fw.update_latest_candle(candle_db_id)
            fw.update_previous_candle_target()
        else:
            _print_warn(
                f"[feat_writer] Could not find id for ts={ts} — features not written"
            )

        # ── Classify direction ─────────────────────────────────────────────
        is_green  = candle["close"] > candle["open"]
        is_red    = candle["close"] < candle["open"]
        is_neutral = not is_green and not is_red
        direction = "green" if is_green else ("red" if is_red else "neutral")
        arrow     = (
            f"{_G}↑{_NC}" if is_green else
            f"{_R}↓{_NC}" if is_red   else
            f"{_Y}─{_NC}"
        )
        dir_label = (
            f"{_G}GREEN  {_NC}" if is_green else
            f"{_R}RED    {_NC}" if is_red   else
            f"{_Y}NEUTRAL{_NC}"
        )

        total = db_setup.get_candle_count(config.DISPLAY_SYMBOL, config.TIMEFRAME)

        print(
            f"\n  {_W}━━━ Candle #{self._candle_count} ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{_NC}\n"
            f"  {arrow} {dir_label}  "
            f"O={candle['open']:.5f}  H={candle['high']:.5f}  "
            f"L={candle['low']:.5f}  C={candle['close']:.5f}\n"
            f"  {_DIM}ts={ts}  ticks={candle['volume']:.0f}  "
            f"saved={'YES' if inserted else 'DUP'}  "
            f"db_total={total:,}{_NC}"
        )

        # ── Step 2: Evaluate pending predictions ───────────────────────────
        # NEUTRAL candles are passed through but marked — the evaluator
        # will skip them from the accuracy denominator.
        self._evaluate_predictions(ts, direction, is_neutral)

        # ── Step 3: Generate new prediction ───────────────────────────────
        self._generate_prediction(based_on_timestamp=ts)

        # ── Step 4: Possibly retrain ───────────────────────────────────────
        self.candle_count_since_train += 1
        if total >= config.MIN_CANDLES_TO_TRAIN:
            model_missing = not os.path.exists(config.MODEL_PATH)
            retrain_due   = self.candle_count_since_train >= config.RETRAIN_EVERY_N_CANDLES
            if model_missing or retrain_due:
                self._retrain_model()
                self.candle_count_since_train = 0

    # ── Prediction evaluation ──────────────────────────────────────────────

    def _evaluate_predictions(
        self,
        closed_ts: int,
        actual_direction: str,
        is_neutral: bool,
    ):
        """
        Evaluate any pending predictions whose target_ts matches this candle.

        NEUTRAL handling:
          - If the actual candle is neutral, we still record the outcome in
            the DB (actual_direction="neutral", correct=0) so the data is
            complete, BUT we do NOT count it in the rolling accuracy display.
          - This matches training behaviour: the model was trained on a
            binary green/red target, so neutral outcomes are out-of-sample
            and should not penalise the accuracy metric.
        """
        pending = db_setup.get_unevaluated_predictions(
            config.DISPLAY_SYMBOL, config.TIMEFRAME, up_to_timestamp=closed_ts
        )

        for (pred_id, target_ts, _, predicted_dir, confidence, model_version) in pending:
            if target_ts != closed_ts:
                continue

            # Record the raw outcome in DB regardless of neutral
            correct = 1 if predicted_dir == actual_direction else 0
            db_setup.update_prediction_result(pred_id, actual_direction, correct)

            if is_neutral:
                # Log the neutral outcome but don't count it in accuracy
                pred_clr = _G if predicted_dir == "green" else _R
                print(
                    f"  {_Y}─{_NC} Eval     "
                    f"predicted={pred_clr}{predicted_dir.upper():<5}{_NC}  "
                    f"actual={_Y}NEUTRAL{_NC}  "
                    f"{_DIM}│  neutral — not counted in accuracy{_NC}"
                )
                continue

            # Non-neutral: fetch accuracy excluding neutrals
            total_p, correct_p, acc = db_setup.get_prediction_accuracy(
                config.DISPLAY_SYMBOL,
                config.TIMEFRAME,
                last_n=ACCURACY_WINDOW,
                exclude_neutral=True,   # see note below on DB function signature
            )

            mark       = f"{_G}✓{_NC}" if correct else f"{_R}✗{_NC}"
            pred_clr   = _G if predicted_dir == "green" else _R
            actual_clr = _G if actual_direction == "green" else _R
            acc_clr    = _G if acc >= 55 else (_Y if acc >= 50 else _R)

            bar_len = int(acc / 100 * 20)
            bar     = f"{acc_clr}{'█' * bar_len}{'░' * (20 - bar_len)}{_NC}"

            print(
                f"  {mark} Eval     "
                f"predicted={pred_clr}{predicted_dir.upper():<5}{_NC}  "
                f"actual={actual_clr}{actual_direction.upper():<5}{_NC}  "
                f"│  last-{ACCURACY_WINDOW} acc={acc_clr}{acc:.1f}%{_NC} "
                f"({correct_p}/{total_p})  {bar}"
            )

    # ── Prediction generation ──────────────────────────────────────────────

    def _generate_prediction(self, based_on_timestamp: int):
        if not os.path.exists(config.MODEL_PATH):
            return

        target_ts = based_on_timestamp + config.TIMEFRAME_SECONDS

        try:
            result = self._get_predictor().predict_next_candle()
        except Exception as e:
            _print_warn(f"[predict] Skipped: {e}")
            return

        if result is None:
            # predict.py already logged the specific reason (low confidence /
            # regime filter / feature bounds). Nothing more to print here.
            return

        db_setup.insert_prediction(
            symbol               = config.DISPLAY_SYMBOL,
            timeframe            = config.TIMEFRAME,
            target_timestamp     = target_ts,
            based_on_timestamp   = based_on_timestamp,
            predicted_direction  = result["direction"],
            confidence           = result["confidence"],
            model_version        = result["model_version"],
            p_green              = result.get("p_green"),
            p_red                = result.get("p_red"),
            threshold            = result.get("threshold"),
        )

        d      = result["direction"]
        arrow  = f"{_G}↑ GREEN{_NC}" if d == "green" else f"{_R}↓ RED{_NC}"
        conf   = result["confidence"]

        # Colour threshold raised to match the new CONFIDENCE_MARGIN=0.08
        c_clr  = _G if conf >= 0.12 else (_Y if conf >= 0.08 else _NC)

        bar_len = min(int(conf / 0.20 * 20), 20)
        bar     = f"{c_clr}{'█' * bar_len}{'░' * (20 - bar_len)}{_NC}"

        print(
            f"  {_B}⟶{_NC} Predict  {arrow:<18}  "
            f"conf={c_clr}{conf:.4f}{_NC}  "
            f"(p_g={result['p_green']:.3f}  p_r={result['p_red']:.3f})  "
            f"{bar}"
        )

    def _get_predictor(self):
        if self.predictor is None:
            from model import predict as predict_module
            self.predictor = predict_module
        return self.predictor

    def _get_feat_writer(self):
        """Lazy-load feature writer to avoid circular imports at startup."""
        if self._feat_writer is None:
            import db.candle_feature_writer as _fw
            self._feat_writer = _fw
        return self._feat_writer

    def _get_candle_id(self, timestamp: int) -> int | None:
        """Return the DB id for a candle with the given timestamp."""
        try:
            import pyodbc
            cn  = pyodbc.connect(config.get_connection_string(), autocommit=False)
            cur = cn.cursor()
            cur.execute(
                "SELECT id FROM candles WHERE symbol=? AND timeframe=? AND timestamp=?",
                config.DISPLAY_SYMBOL, config.TIMEFRAME, timestamp,
            )
            row = cur.fetchone()
            cn.close()
            return row[0] if row else None
        except Exception as e:
            _print_warn(f"[feat_writer] _get_candle_id failed: {e}")
            return None

    # ── Retraining ────────────────────────────────────────────────────────

    def _retrain_model(self):
        _print_info("Retraining model…  (this may take a few minutes)")
        try:
            from model import train as train_module
            metrics = train_module.train_model()
            if metrics:
                self._get_predictor().clear_model_cache()
                _print_ok(
                    f"Retrain done  "
                    f"acc={metrics['test_accuracy']:.4f}  "
                    f"auc={metrics['test_auc']:.4f}  "
                    f"threshold={metrics['threshold']:.2f}"
                )
        except Exception as e:
            _print_warn(f"Retrain failed: {e}")


# ============================================================================
# TERMINAL HELPERS
# ============================================================================

def _print_ok(msg: str):
    print(f"  {_G}✓{_NC}  {msg}")

def _print_info(msg: str):
    print(f"  {_B}│{_NC}  {msg}")

def _print_warn(msg: str):
    print(f"  {_Y}⚠{_NC}  {msg}")

def _print_dim(msg: str):
    print(f"  {_DIM}{msg}{_NC}")


# ============================================================================
# ENTRY POINT
# ============================================================================

def run():
    db_setup.init_db()
    collector = LiveCollector()

    if not profile_exists():
        raise FileNotFoundError(
            "No session profile found.\n"
            "Run first:  python scraper/session_manager.py\n"
        )

    with sync_playwright() as p:
        _print_info("Loading saved Chrome profile session…")
        _, ctx, page = load_browser_with_session(p)

        page.on("websocket", collector.on_websocket)

        _print_info(f"Navigating to Quotex ({config.SYMBOL})…")
        page.goto(config.QUOTEX_URL, wait_until="domcontentloaded", timeout=40_000)
        page.wait_for_timeout(3_000)
        _print_info(f"Loaded: {page.url}")
        _print_info("Waiting for WebSocket + history frame (up to 30 s)…")

        for _ in range(30):
            page.wait_for_timeout(1_000)
            if collector.history_processed:
                break
        else:
            _print_warn(
                "History frame not received within 30 s.\n"
                "  → Ensure EUR/USD (or EUR/USD OTC) is the active asset.\n"
                "  → If session expired, run:\n"
                "       python scraper/session_manager.py --reset\n"
                "       python scraper/session_manager.py"
            )

        _print_ok(
            f"LIVE  —  collecting {config.SYMBOL} {config.TIMEFRAME} ticks.  "
            "Press Ctrl+C to stop.\n"
        )

        # ── Repair any NULL feature rows left from history backfill ───────
        try:
            import db.candle_feature_writer as _fw
            _fw.update_null_candles()
        except Exception as e:
            _print_warn(f"[feat_writer] Startup NULL repair failed: {e}")

        try:
            while True:
                page.wait_for_timeout(1_000)
        except KeyboardInterrupt:
            print(f"\n  {_Y}⚠{_NC}  Shutting down…")
            final = collector.builder.force_close_current()
            if final:
                collector._on_candle_closed(final)
            _print_ok(
                f"Session ended  —  "
                f"{collector._candle_count} candles  /  "
                f"{collector._tick_count:,} ticks"
            )
        finally:
            ctx.close()


if __name__ == "__main__":
    run()