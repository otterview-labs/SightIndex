"""Request-scoped stage measurements, also available to the offline replay tool."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

from starlette.datastructures import MutableHeaders

_measurements: ContextVar[dict[str, float] | None] = ContextVar("reid_measurements", default=None)


@contextmanager
def timing_span(name):
    stats = _measurements.get()
    if stats is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        stats[name] = stats.get(name, 0.0) + (perf_counter() - started) * 1000


def measure_stage(name):
    def decorate(fn):
        @wraps(fn)
        def timed(*args, **kwargs):
            with timing_span(name):
                return fn(*args, **kwargs)

        return timed

    return decorate


class ReidTimingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/reid/"):
            await self.app(scope, receive, send)
            return
        stats = {}
        token = _measurements.set(stats)
        started = perf_counter()

        async def timed_send(message):
            if message["type"] == "http.response.start":
                stats["total"] = (perf_counter() - started) * 1000
                MutableHeaders(scope=message)["Server-Timing"] = ", ".join(
                    f"{name};dur={ms:.2f}" for name, ms in stats.items()
                )
            await send(message)

        try:
            await self.app(scope, receive, timed_send)
        finally:
            _measurements.reset(token)
