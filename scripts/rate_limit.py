"""Limits how often one visitor may call a route, so that nobody monopolises a small instance."""

import ipaddress
import math
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

WINDOW_SECONDS = 60


def visitor_of(request: Request) -> str:
    """The visitor's address. The API only listens on 127.0.0.1, so its callers are the proxy
    (launcher/Caddyfile) and the web app, which both say for whom they ask in X-Client-IP.
    For IPv6 it is the /64 network: one subscriber holds all of its addresses."""
    address = request.headers.get("X-Client-IP") or (request.client.host if request.client else "")
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    return str(ipaddress.ip_network((ip.packed, 64), strict=False)) if ip.version == 6 else address


class RateLimit:
    """A route dependency: at most `per_minute` requests per visitor over the last minute."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._requests: dict[str, deque[float]] = {}  # visitor -> times of the accepted requests
        self._lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        visitor, now = visitor_of(request), time.time()
        with self._lock:
            # Forget the visitors of more than a minute ago: the table never grows with time.
            for other in [v for v, times in self._requests.items() if times[-1] <= now - WINDOW_SECONDS]:
                del self._requests[other]
            times = self._requests.setdefault(visitor, deque())
            while times and times[0] <= now - WINDOW_SECONDS:
                times.popleft()
            if len(times) < self.per_minute:
                times.append(now)
                return
            wait = max(1, math.ceil(times[0] + WINDOW_SECONDS - now))
        raise HTTPException(
            429,
            f"Trop de requêtes : {self.per_minute} par minute au maximum. Réessayez dans {wait} s.",
            headers={"Retry-After": str(wait)},
        )
