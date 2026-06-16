"""
scraper/live_collector.py
Main live data pipeline:

    1. Opens Quotex using the saved persistent Chrome profile
    2. Intercepts WebSocket frames on the Socket.IO connection
    3. Parses "quotes/stream" tick messages for EURUSD_otc
    4. Feeds ticks into CandleBuilder → closed 1-min candles
    5. On each closed candle:
        a. Stores it in SQL Server
        b. Evaluates any pending prediction for this candle
        c. Generates a NEW prediction for the next candle and stores it
        d. Periodically triggers model retraining
"""

import os
import re
import sys
import json

from patchright.sync_api import sync_playwright

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config
from db import db_setup
from scraper.candle_builder import CandleBuilder
from scraper.session_manager import load_browser_with_session, profile_exists


# ---------------------------------------------------------------------------
# Socket.IO events we silently ignore
# ---------------------------------------------------------------------------
IGNORED_EVENTS = {
    "instruments/list",
    "s_balance/list",
    "settings/list",
    "orders/closed/list",
    "orders/opened/list",
    "s_drawing/load",
    "pending/list",
    "s_indicator/list",
    "depth/change",
    "chart_notification/get",
    "drawing/load",
    "indicator/list",
    "balance/list",
    "tick",
    "s_authorization",
}

ATTACHMENT_ENVELOPE_RE = re.compile(r'^451-\["([^"]+)"')
SIMPLE_EVENT_RE        = re.compile(r'^42\[(".*?")\s*(?:,(.*))?\]$', re.DOTALL)


# ---------------------------------------------------------------------------
# Binary frame decoding
# ---------------------------------------------------------------------------

def _decode_binary(data: bytes):
    """Decode 0x04-prefixed JSON binary frame. Returns parsed object or None."""
    for start in range(min(4, len(data))):
        chunk = data[start:]
        if chunk and chunk[0:1] in (b'[', b'{'):
            try:
                return json.loads(chunk.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
    return None


def _extract_ticks(payload) -> list:
    """
    Extract (symbol, timestamp, price) from quotes/stream payload.
    Format: [["EURUSD_otc", timestamp_float, price_float, dir_int]]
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
    Extract (timestamp, price) from history/list/v2 payload.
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


# ---------------------------------------------------------------------------
# LiveCollector
# ---------------------------------------------------------------------------

class LiveCollector:

    def __init__(self):
        self.builder  = CandleBuilder(timeframe_seconds=config.TIMEFRAME_SECONDS)
        self.candle_count_since_train = 0
        self.predictor = None

        self.history_processed = False
        self._pending_event    = None

        self._tick_count   = 0
        self._candle_count = 0

    # ------------------------------------------------------------------
    # WebSocket wiring
    # ------------------------------------------------------------------

    def on_websocket(self, ws):
        print(f"[ws] connected: {ws.url}")
        ws.on("framereceived", self._on_frame_received)
        ws.on("close", lambda: print("[ws] closed"))

    def _on_frame_received(self, payload):
        if isinstance(payload, bytes):
            self._handle_binary(payload)
            return

        text = (
            payload.strip()
            if isinstance(payload, str)
            else payload.decode("utf-8", errors="replace").strip()
        )

        # EIO heartbeat / connect frames
        if text in ("2", "3", "40", "41"):
            return

        # 451- attachment envelope → next binary frame is its payload
        m = ATTACHMENT_ENVELOPE_RE.match(text)
        if m:
            self._pending_event = m.group(1)
            return

    # ------------------------------------------------------------------
    # Binary handler
    # ------------------------------------------------------------------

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

        # All other unknown events are silently ignored.

    # ------------------------------------------------------------------
    # History backfill
    # ------------------------------------------------------------------

    def _handle_history(self, decoded):
        if self.history_processed:
            return

        ticks = _extract_history(decoded)
        if not ticks:
            print("[history] WARNING: history frame received but no ticks extracted.")
            self.history_processed = True
            return

        ticks = sorted(ticks, key=lambda x: x[0])
        print(f"[history] received {len(ticks)} historical ticks, building candles...")

        backfill = CandleBuilder(timeframe_seconds=config.TIMEFRAME_SECONDS)
        closed   = []
        for ts, price in ticks:
            c = backfill.add_tick(ts, price)
            if c:
                closed.append(c)

        if not closed:
            print("[history] no complete candles built from history data.")
            self.history_processed = True
            return

        inserted, dupes = db_setup.insert_candles_bulk(
            closed, config.DISPLAY_SYMBOL, config.TIMEFRAME, source="historical"
        )
        total = db_setup.get_candle_count(config.DISPLAY_SYMBOL, config.TIMEFRAME)
        print(
            f"[history] backfilled {inserted} candles ({dupes} duplicates). "
            f"Range: {closed[0]['timestamp']} → {closed[-1]['timestamp']}"
        )
        print(f"[history] total candles in DB: {total}")
        self.history_processed = True

    # ------------------------------------------------------------------
    # Live tick → candle
    # ------------------------------------------------------------------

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

        direction = (
            "green"   if candle["close"] > candle["open"] else
            "red"     if candle["close"] < candle["open"] else
            "neutral"
        )

        total = db_setup.get_candle_count(config.DISPLAY_SYMBOL, config.TIMEFRAME)
        print(
            f"[candle #{self._candle_count}] ts={ts}  "
            f"O={candle['open']:.5f}  H={candle['high']:.5f}  "
            f"L={candle['low']:.5f}  C={candle['close']:.5f}  "
            f"({direction}, ticks={candle['volume']}, "
            f"saved={'YES' if inserted else 'DUP'}, db_total={total})"
        )

        self._evaluate_predictions(ts, direction)
        self._generate_prediction(based_on_timestamp=ts)

        self.candle_count_since_train += 1
        if total >= config.MIN_CANDLES_TO_TRAIN:
            model_missing = not os.path.exists(config.MODEL_PATH)
            retrain_due   = self.candle_count_since_train >= config.RETRAIN_EVERY_N_CANDLES
            if model_missing or retrain_due:
                self._retrain_model()
                self.candle_count_since_train = 0

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _get_predictor(self):
        if self.predictor is None:
            from model import predict as predict_module
            self.predictor = predict_module
        return self.predictor

    def _evaluate_predictions(self, closed_ts: int, actual_direction: str):
        pending = db_setup.get_unevaluated_predictions(
            config.DISPLAY_SYMBOL, config.TIMEFRAME, up_to_timestamp=closed_ts
        )
        for (pred_id, target_ts, _, predicted_dir, confidence, model_version) in pending:
            if target_ts == closed_ts:
                correct = 1 if predicted_dir == actual_direction else 0
                db_setup.update_prediction_result(pred_id, actual_direction, correct)
                total_p, correct_p, acc = db_setup.get_prediction_accuracy(
                    config.DISPLAY_SYMBOL, config.TIMEFRAME, last_n=50
                )
                mark = "✓" if correct else "✗"
                print(
                    f"[eval] {mark} predicted={predicted_dir} actual={actual_direction}  "
                    f"| last-50 acc={acc:.1f}% ({correct_p}/{total_p})"
                )

    def _generate_prediction(self, based_on_timestamp: int):
        if not os.path.exists(config.MODEL_PATH):
            return
        target_ts = based_on_timestamp + config.TIMEFRAME_SECONDS
        try:
            result = self._get_predictor().predict_next_candle()
        except Exception as e:
            print(f"[predict] skipped: {e}")
            return
        if result is None:
            return
        db_setup.insert_prediction(
            symbol               = config.DISPLAY_SYMBOL,
            timeframe            = config.TIMEFRAME,
            target_timestamp     = target_ts,
            based_on_timestamp   = based_on_timestamp,
            predicted_direction  = result["direction"],
            confidence           = result["confidence"],
            model_version        = result["model_version"],
        )
        print(
            f"[predict] next → {result['direction'].upper():5s}  "
            f"conf={result['confidence']:.2f}  "
            f"(green={result['p_green']:.2f} red={result['p_red']:.2f})"
        )

    def _retrain_model(self):
        print("[train] Retraining model...")
        try:
            from model import train as train_module
            metrics = train_module.train_model()
            if metrics:
                print(
                    f"[train] Done.  "
                    f"hold-out acc={metrics['test_accuracy']:.4f}  "
                    f"auc={metrics['test_auc']:.4f}"
                )
        except Exception as e:
            print(f"[train] Failed: {e}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run():
    db_setup.init_db()
    collector = LiveCollector()

    if not profile_exists():
        raise FileNotFoundError(
            "No session profile found.\n"
            "Run first:  python scraper/session_manager.py\n"
        )

    with sync_playwright() as p:
        print("[main] Loading saved Chrome profile session...")
        _, ctx, page = load_browser_with_session(p)

        # Register BEFORE navigation — catch every WS from the first frame
        page.on("websocket", collector.on_websocket)

        print(f"[main] Navigating to Quotex ({config.SYMBOL})...")
        page.goto(config.QUOTEX_URL, wait_until="domcontentloaded", timeout=40_000)
        page.wait_for_timeout(3_000)
        print(f"[main] Loaded: {page.url}")
        print("[main] Waiting for WebSocket + initial history frame (up to 30s)...")

        for _ in range(30):
            page.wait_for_timeout(1_000)
            if collector.history_processed:
                break
        else:
            print(
                "[main] WARNING: history frame not received within 30 s.\n"
                "       Ensure EUR/USD (or EUR/USD OTC) is the active asset.\n"
                "       If session expired run:\n"
                "         python scraper/session_manager.py --reset\n"
                "         python scraper/session_manager.py"
            )

        print(f"[main] Live — collecting {config.SYMBOL} ticks. Press Ctrl+C to stop.\n")

        try:
            while True:
                page.wait_for_timeout(1_000)
        except KeyboardInterrupt:
            print("\n[main] Shutting down...")
            final = collector.builder.force_close_current()
            if final:
                collector._on_candle_closed(final)
            print(
                f"[main] Session: {collector._candle_count} candles, "
                f"{collector._tick_count} ticks."
            )
        finally:
            ctx.close()


if __name__ == "__main__":
    run()