"""`functools.lru_cache` compatible memoizing function decorators."""

from __future__ import annotations

__all__ = ("fifo_cache", "lfu_cache", "lru_cache", "rr_cache", "ttl_cache")

import math
import random
import time
from collections.abc import Callable, MutableMapping
from threading import Condition, RLock
from typing import Any

from . import FIFOCache, LFUCache, LRUCache, RRCache, TTLCache, cached, keys


class _UnboundTTLCache(TTLCache):
    def __init__(self, ttl: Any, timer: Callable[[], Any]) -> None:
        TTLCache.__init__(self, math.inf, ttl, timer)

    @property
    def maxsize(self) -> None:  # type: ignore
        return None


def _cache(
    cache: MutableMapping[Any, Any],
    maxsize: int | None,
    typed: bool,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(func):
        # Like functools.lru_cache, this has to be thread-safe.  Using
        # a condition variable also prevents cache stampedes.  Passing
        # its lock separately skips the Python-level __enter__() and
        # __exit__() methods of Condition on every call.
        key = keys.typedkey if typed else keys.hashkey
        lock = RLock()
        wrapper = cached(
            cache=cache, key=key, lock=lock, condition=Condition(lock), info=True
        )(func)
        wrapper.cache_parameters = lambda: {"maxsize": maxsize, "typed": typed}  # type: ignore
        return wrapper

    return decorator


def fifo_cache(maxsize: int | None | Callable[..., Any] = 128, typed: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]] | Callable[..., Any]:
    """Decorator to wrap a function with a memoizing callable that saves
    up to `maxsize` results based on a First In First Out (FIFO)
    algorithm.

    """
    if maxsize is None:
        return _cache({}, None, typed)
    elif callable(maxsize):
        return _cache(FIFOCache(128), 128, typed)(maxsize)
    else:
        return _cache(FIFOCache(maxsize), maxsize, typed)


def lfu_cache(maxsize: int | None | Callable[..., Any] = 128, typed: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]] | Callable[..., Any]:
    """Decorator to wrap a function with a memoizing callable that saves
    up to `maxsize` results based on a Least Frequently Used (LFU)
    algorithm.

    """
    if maxsize is None:
        return _cache({}, None, typed)
    elif callable(maxsize):
        return _cache(LFUCache(128), 128, typed)(maxsize)
    else:
        return _cache(LFUCache(maxsize), maxsize, typed)


def lru_cache(maxsize: int | None | Callable[..., Any] = 128, typed: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]] | Callable[..., Any]:
    """Decorator to wrap a function with a memoizing callable that saves
    up to `maxsize` results based on a Least Recently Used (LRU)
    algorithm.

    """
    if maxsize is None:
        return _cache({}, None, typed)
    elif callable(maxsize):
        return _cache(LRUCache(128), 128, typed)(maxsize)
    else:
        return _cache(LRUCache(maxsize), maxsize, typed)


def rr_cache(maxsize: int | None | Callable[..., Any] = 128, choice: Callable[..., Any] = random.choice, typed: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]] | Callable[..., Any]:
    """Decorator to wrap a function with a memoizing callable that saves
    up to `maxsize` results based on a Random Replacement (RR)
    algorithm.

    """
    if maxsize is None:
        return _cache({}, None, typed)
    elif callable(maxsize):
        return _cache(RRCache(128, choice), 128, typed)(maxsize)
    else:
        return _cache(RRCache(maxsize, choice), maxsize, typed)


def ttl_cache(maxsize: int | None | Callable[..., Any] = 128, ttl: Any = 600, timer: Callable[[], Any] = time.monotonic, typed: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]] | Callable[..., Any]:
    """Decorator to wrap a function with a memoizing callable that saves
    up to `maxsize` results based on a Least Recently Used (LRU)
    algorithm with a per-item time-to-live (TTL) value.

    """
    if maxsize is None:
        return _cache(_UnboundTTLCache(ttl, timer), None, typed)
    elif callable(maxsize):
        return _cache(TTLCache(128, ttl, timer), 128, typed)(maxsize)
    else:
        return _cache(TTLCache(maxsize, ttl, timer), maxsize, typed)
