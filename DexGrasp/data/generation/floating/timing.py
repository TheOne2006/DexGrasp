"""Optional exclusive host-side stage times for each scene attempt."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import os
import time

from .records import atomic_json

_current = ContextVar("scene_timing", default=None)


@contextmanager
def record(root, enabled):
    if not enabled:
        yield
        return
    totals, stack = {}, []
    token = _current.set((totals, stack))
    start = time.perf_counter()
    try:
        yield
    finally:
        _current.reset(token)
        atomic_json(root / "timings" / f"{os.getpid()}-{time.time_ns()}.json",
                    dict(pid=os.getpid(), elapsed_s=time.perf_counter()-start, exclusive_s=totals))


def stage(name):
    def decorate(func):
        @wraps(func)
        def wrapped(*args, **kwargs):
            state = _current.get()
            if state is None:
                return func(*args, **kwargs)
            totals, stack = state
            start = time.perf_counter()
            stack.append(0.)
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                nested = stack.pop()
                totals[name] = totals.get(name, 0.) + elapsed - nested
                if stack:
                    stack[-1] += elapsed
        return wrapped
    return decorate
