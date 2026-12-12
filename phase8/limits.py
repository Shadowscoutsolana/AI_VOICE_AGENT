"""
limits.py - Phase 8.1: per-visitor call limit

The public demo link can be shared, and every call costs voice credit. The server
already caps calls AT ONCE (MAX_CALLS) and the money per run (SPEND_LIMIT_RUPEES).
This caps how many calls ONE visitor can start:

    VISITOR_MAX_CALLS calls per VISITOR_WINDOW_MINUTES (default: 5 per 60 min)

Who is "one visitor"?
  * browser call  -> their IP address. Behind the Cloudflare tunnel every request
    reaches us from 127.0.0.1, so the real address comes from the CF-Connecting-IP
    header that Cloudflare adds. (The server listens on 127.0.0.1 only, so nobody
    can reach it without the tunnel and fake that header.)
  * phone call    -> the caller's number.

It's a "sliding window": we keep the start time of each visitor's recent calls and
forget the ones older than the window. Kept in memory - a server restart clears it,
which is fine for a demo.
"""

import os
import time
from collections import defaultdict, deque


class VisitorLimit:
    def __init__(self, max_calls: int | None = None, window_s: float | None = None,
                 clock=time.monotonic):
        self.max_calls = int(os.getenv("VISITOR_MAX_CALLS", "5")) if max_calls is None else max_calls
        self.window_s = (float(os.getenv("VISITOR_WINDOW_MINUTES", "60")) * 60
                         if window_s is None else window_s)
        self._clock = clock
        self._calls: dict[str, deque[float]] = defaultdict(deque)

    def check(self, visitor: str) -> float:
        """0 = allowed (and counted). Otherwise: seconds until they may call again."""
        if self.max_calls <= 0 or not visitor:
            return 0.0                              # limit switched off / unknown visitor
        now = self._clock()
        recent = self._calls[visitor]
        while recent and recent[0] <= now - self.window_s:
            recent.popleft()                        # older than the window: forget
        if len(recent) >= self.max_calls:
            return recent[0] + self.window_s - now
        recent.append(now)
        if len(self._calls) > 10_000:               # never grow without bound
            self._forget_idle(now)
        return 0.0

    def _forget_idle(self, now: float) -> None:
        for visitor in [v for v, q in self._calls.items() if not q or q[-1] <= now - self.window_s]:
            del self._calls[visitor]


def visitor_ip(headers, client_host: str | None) -> str:
    """The browser's real IP: Cloudflare's header if we're behind the tunnel."""
    return (headers.get("cf-connecting-ip") or client_host or "").strip()


def wait_text(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    return f"{minutes} minute{'s' if minutes != 1 else ''}"
