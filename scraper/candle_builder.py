"""
scraper/candle_builder.py
Aggregates raw price ticks (timestamp, price) into OHLC candles for a fixed
timeframe (e.g. 60 seconds). Fed ticks one at a time as they arrive from
the WebSocket stream.
"""


class CandleBuilder:
    """
    Maintains the currently-forming candle and emits it as "closed"
    once a tick arrives belonging to the next time bucket.
    """

    def __init__(self, timeframe_seconds=60):
        self.timeframe_seconds = timeframe_seconds
        self.current_bucket_start = None
        self.current_candle = None  # dict: open, high, low, close, tick_count

    def _bucket_start(self, timestamp):
        """Round a unix timestamp down to the start of its timeframe bucket."""
        return int(timestamp // self.timeframe_seconds) * self.timeframe_seconds

    def add_tick(self, timestamp, price):
        """
        Add a new tick. Returns a finished candle dict if this tick caused
        the previous candle to close, otherwise returns None.
        """
        bucket_start = self._bucket_start(timestamp)
        closed_candle = None

        if self.current_bucket_start is None:
            self._start_new_candle(bucket_start, price)

        elif bucket_start == self.current_bucket_start:
            self.current_candle["high"]  = max(self.current_candle["high"], price)
            self.current_candle["low"]   = min(self.current_candle["low"], price)
            self.current_candle["close"] = price
            self.current_candle["tick_count"] += 1

        elif bucket_start > self.current_bucket_start:
            closed_candle = self._finalize_current_candle()
            self._start_new_candle(bucket_start, price)

        else:
            # Out-of-order / late tick — silently ignored
            pass

        return closed_candle

    def _start_new_candle(self, bucket_start, price):
        self.current_bucket_start = bucket_start
        self.current_candle = {
            "open":       price,
            "high":       price,
            "low":        price,
            "close":      price,
            "tick_count": 1,
        }

    def _finalize_current_candle(self):
        c = self.current_candle
        return {
            "timestamp": self.current_bucket_start,
            "open":      c["open"],
            "high":      c["high"],
            "low":       c["low"],
            "close":     c["close"],
            "volume":    c["tick_count"],
        }

    def force_close_current(self):
        """
        Force-close the currently forming candle (e.g. on shutdown).
        Returns the candle dict or None if no candle is forming.
        """
        if self.current_candle is None:
            return None
        candle = self._finalize_current_candle()
        self.current_candle       = None
        self.current_bucket_start = None
        return candle

    def get_forming_candle(self):
        """
        Return the currently-forming (not yet closed) candle, or None.
        Useful for live display / "current candle so far".
        """
        if self.current_candle is None:
            return None
        candle = self._finalize_current_candle()
        candle["is_closed"] = False
        return candle