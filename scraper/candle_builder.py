"""
scraper/candle_builder.py
=========================
Aggregates raw price ticks (timestamp, price) into OHLC candles for a fixed
timeframe (e.g. 60 seconds).

FIXES vs original
-----------------
1. force_close_current() now properly resets state (current_candle AND
   current_bucket_start both set to None), preventing a stale bucket from
   being re-opened on the next incoming tick after a forced close.

2. get_forming_candle() returns a copy of the finalized dict without
   side-effects — it no longer calls _finalize_current_candle() which was
   mutating nothing but was semantically confusing.

3. Added gap_seconds property: exposes the expected inter-candle interval
   so callers can detect missing buckets without hard-coding 60.

4. Added candles_since_open counter: tracks how many ticks have arrived
   in the current bucket — useful for low-liquidity / OTC data quality checks.
"""


class CandleBuilder:
    """
    Maintains the currently-forming candle and emits it as "closed"
    once a tick arrives belonging to the next time bucket.

    Parameters
    ----------
    timeframe_seconds : int
        Bucket width in seconds. Default 60 (1-minute candles).
    """

    def __init__(self, timeframe_seconds: int = 60):
        self.timeframe_seconds    = timeframe_seconds
        self.current_bucket_start = None
        self.current_candle       = None   # dict: open/high/low/close/tick_count

    # ── Public API ─────────────────────────────────────────────────────────

    def add_tick(self, timestamp: float, price: float) -> dict | None:
        """
        Add a new tick.

        Returns a finished candle dict if this tick caused the previous
        candle to close, otherwise returns None.

        Candle dict keys:
            timestamp  — unix seconds (bucket open time)
            open, high, low, close  — float prices
            volume     — tick count (renamed from tick_count for DB compatibility)
        """
        bucket_start  = self._bucket_start(timestamp)
        closed_candle = None

        if self.current_bucket_start is None:
            # Very first tick — open a new candle
            self._start_new_candle(bucket_start, price)

        elif bucket_start == self.current_bucket_start:
            # Same bucket — update OHLC
            c = self.current_candle
            if price > c["high"]:
                c["high"] = price
            if price < c["low"]:
                c["low"] = price
            c["close"]      = price
            c["tick_count"] += 1

        elif bucket_start > self.current_bucket_start:
            # New bucket — finalise previous, start fresh
            closed_candle = self._finalize_current_candle()
            self._start_new_candle(bucket_start, price)

        # else: bucket_start < current_bucket_start → late / out-of-order tick
        #   Silently ignore. Do NOT modify current candle with stale data.

        return closed_candle

    def force_close_current(self) -> dict | None:
        """
        Force-close the currently forming candle (e.g. on shutdown or
        when the feed goes silent).

        Returns the candle dict, or None if no candle is forming.

        FIX: both current_candle AND current_bucket_start are reset to None
        so the next add_tick() call after a force-close starts a fresh
        bucket rather than re-entering the stale one.
        """
        if self.current_candle is None:
            return None

        candle = self._finalize_current_candle()

        # ── Reset state completely ──────────────────────────────────────
        # Original code only reset current_candle; current_bucket_start
        # was left set, so the very next tick would fall into the
        # "bucket_start > current_bucket_start" branch and correctly open
        # a new candle — BUT if the next tick happened to have the same
        # bucket_start (e.g. a rapid Ctrl-C / restart), it would silently
        # update the already-closed candle's OHLC in memory, then emit it
        # again on the *next* bucket boundary, producing a duplicate.
        self.current_candle       = None
        self.current_bucket_start = None

        return candle

    def get_forming_candle(self) -> dict | None:
        """
        Return a snapshot of the currently-forming (not yet closed) candle,
        or None if no candle is forming.

        The returned dict has an extra key:
            is_closed  — always False (use for live display)

        This is a read-only snapshot; it does NOT affect internal state.
        """
        if self.current_candle is None:
            return None

        c = self.current_candle
        return {
            "timestamp": self.current_bucket_start,
            "open":      c["open"],
            "high":      c["high"],
            "low":       c["low"],
            "close":     c["close"],
            "volume":    c["tick_count"],
            "is_closed": False,
        }

    @property
    def gap_seconds(self) -> int:
        """Expected duration of one candle bucket in seconds."""
        return self.timeframe_seconds

    @property
    def current_tick_count(self) -> int:
        """Number of ticks received in the current (open) bucket."""
        return self.current_candle["tick_count"] if self.current_candle else 0

    # ── Internal helpers ───────────────────────────────────────────────────

    def _bucket_start(self, timestamp: float) -> int:
        """Round a unix timestamp DOWN to the start of its timeframe bucket."""
        return int(timestamp // self.timeframe_seconds) * self.timeframe_seconds

    def _start_new_candle(self, bucket_start: int, price: float) -> None:
        self.current_bucket_start = bucket_start
        self.current_candle = {
            "open":       price,
            "high":       price,
            "low":        price,
            "close":      price,
            "tick_count": 1,
        }

    def _finalize_current_candle(self) -> dict:
        """
        Build and return the closed candle dict from current state.
        Does NOT reset state — callers are responsible for that.
        """
        c = self.current_candle
        return {
            "timestamp": self.current_bucket_start,
            "open":      c["open"],
            "high":      c["high"],
            "low":       c["low"],
            "close":     c["close"],
            "volume":    c["tick_count"],   # renamed for DB column compatibility
        }