"""Tiny in-process sliding-window rate limiter (per client key). Use Redis for multi-worker deployments."""
import threading
import time
from collections import deque


class RateLimiter:
    def __init__(self, max_requests: int, window_s: float, clock=time.monotonic) -> None:
        self.max, self.window, self.clock = max_requests, window_s, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Record a request. Returns None if allowed, else seconds until the client may retry."""
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.max:
                return self.window - (now - hits[0])
            hits.append(now)
            if len(self._hits) > 10_000:                      # drop idle clients
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
                    del self._hits[k]
            return None
