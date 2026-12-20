"""Extensible memoizing collections and decorators."""

from __future__ import annotations

__all__ = (
    "Cache",
    "CacheInfo",
    "FIFOCache",
    "LFUCache",
    "LRUCache",
    "RRCache",
    "TLRUCache",
    "TTLCache",
    "cached",
    "cachedmethod",
)

__version__ = "8.0.5"

import collections
import collections.abc
import functools
import heapq
import random
import time
from typing import Any, TypeVar
from typing import ContextManager as _ContextManager

from . import keys

_V = TypeVar("_V")
_KT = TypeVar("_KT")
_T = TypeVar("_T")
_C = TypeVar("_C", bound="Cache")
_LFU = TypeVar("_LFU", bound="LFUCache")
_RR = TypeVar("_RR", bound="RRCache")
_TTC = TypeVar("_TTC", bound="TTLCache")
_F = TypeVar("_F", bound=collections.abc.Callable[..., Any])


class Cache(collections.abc.MutableMapping):
    """Mutable mapping to serve as a simple cache or cache base class."""

    __marker = object()

    __size: dict[Any, float] | None = None

    def __init__(
        self,
        maxsize: float,
        getsizeof: collections.abc.Callable[[_V], float] | None = None,
    ) -> None:
        if maxsize < 0:
            raise ValueError("maxsize must be non-negative")
        if getsizeof is not None:
            self.getsizeof = getsizeof
        if self.getsizeof is not Cache.getsizeof:
            self.__size = {}
        self.__data: dict[Any, Any] = {}
        self.__currsize: float = 0
        self.__maxsize: float = maxsize

    def __repr__(self) -> str:
        return "%s(%s, maxsize=%r, currsize=%r)" % (
            type(self).__name__,
            repr(self.__data),
            self.__maxsize,
            self.__currsize,
        )

    def __getitem__(self, key: Any) -> Any:
        try:
            return self.__data[key]
        except KeyError:
            return self.__missing__(key)

    def __setitem__(self, key, value):
        data = self.__data
        size = self.__size
        maxsize = self.__maxsize
        if size is None:
            if maxsize < 1:
                raise ValueError("value too large")
            elif key in data:
                data[key] = value
            else:
                while self.__currsize + 1 > maxsize:
                    self.popitem()
                data[key] = value
                self.__currsize += 1
        else:
            itemsize = self.getsizeof(value)
            if itemsize > maxsize:
                raise ValueError("value too large")
            if itemsize < 0:
                raise ValueError("value size must be non-negative")
            if key not in data:
                diffsize = itemsize
                while self.__currsize + diffsize > maxsize:
                    self.popitem()
            else:
                diffsize = itemsize - size[key]
                while self.__currsize + diffsize > maxsize:
                    self.popitem()
                    if key not in data:
                        diffsize = itemsize
            data[key] = value
            size[key] = itemsize
            self.__currsize += diffsize

    def __delitem__(self, key):
        size = self.__size
        if size is None:
            del self.__data[key]
            self.__currsize -= 1
        else:
            itemsize = size.pop(key)
            del self.__data[key]
            self.__currsize -= itemsize

    def __contains__(self, key):
        return key in self.__data

    def __missing__(self, key: Any) -> Any:
        raise KeyError(key)

    def __iter__(self) -> collections.abc.Iterator[Any]:
        return iter(self.__data)

    def __len__(self) -> int:
        return len(self.__data)

    # Instance attributes are shared with the copy, except for the
    # cache's own data.  Subclasses providing additional attributes
    # that must not be shared should implement their own __copy__.

    def __copy__(self: _C) -> _C:
        cls = type(self)
        copy = cls.__new__(cls)
        copy.__dict__.update(self.__dict__)
        copy.__data = self.__data.copy()
        if self.__size is not None:
            copy.__size = self.__size.copy()
        return copy

    # Note that we cannot simply inherit get(), pop() and setdefault()
    # from MutableMapping, since these rely on __getitem__ raising a
    # KeyError on cache miss.  This is not the case if __missing__ is
    # implemented for a Cache subclass, so we have to roll our own,
    # somewhat less elegant versions.

    def get(self, key: _KT, default: _T | None = None) -> _V | _T | None:
        if key in self:
            return self[key]
        else:
            return default

    def pop(self, key: _KT, default: _T | object = __marker) -> _V | _T | object:
        if key in self:
            value = self[key]
            del self[key]
        elif default is self.__marker:
            raise KeyError(key)
        else:
            value = default
        return value

    def setdefault(self, key: _KT, default: _T | None = None) -> _V | _T | None:
        if key in self:
            value = self[key]
        else:
            self[key] = value = default
        return value

    # Although the MutableMapping.clear() default implementation works
    # perfectly well, it calls popitem() in a loop until the cache is
    # empty, resulting in O(n) complexity.  For large caches, this
    # becomes a significant performance bottleneck, so we provide an
    # optimized version for each Cache subclass.

    def clear(self) -> None:
        size = self.__size
        if size is not None:
            size.clear()
        self.__data.clear()
        self.__currsize = 0

    @property
    def maxsize(self) -> float:
        """The maximum size of the cache."""
        return self.__maxsize

    @property
    def currsize(self) -> float:
        """The current size of the cache."""
        return self.__currsize

    @staticmethod
    def getsizeof(value):
        """Return the size of a cache element's value."""
        return 1


class FIFOCache(Cache):
    """First In First Out (FIFO) cache implementation."""

    def __init__(
        self,
        maxsize: float,
        getsizeof: collections.abc.Callable[[_V], float] | None = None,
    ) -> None:
        Cache.__init__(self, maxsize, getsizeof)
        self.__order: collections.OrderedDict[Any, None] = collections.OrderedDict()

    def __setitem__(
        self, key: _KT, value: _V, cache_setitem=Cache.__setitem__
    ) -> None:
        cache_setitem(self, key, value)
        if key in self.__order:
            self.__order.move_to_end(key)
        else:
            self.__order[key] = None

    def __delitem__(
        self, key: _KT, cache_delitem=Cache.__delitem__
    ) -> None:
        cache_delitem(self, key)
        del self.__order[key]

    def __copy__(self) -> FIFOCache:
        copy = super().__copy__()
        copy.__order = self.__order.copy()
        return copy

    def popitem(self) -> tuple[_KT, _V]:
        """Remove and return the `(key, value)` pair first inserted."""
        try:
            key = next(iter(self.__order))
        except StopIteration:
            raise KeyError("%s is empty" % type(self).__name__) from None
        else:
            value = Cache.__getitem__(self, key)
            del self[key]
            return (key, value)

    def clear(self) -> None:
        Cache.clear(self)
        self.__order.clear()


class LFUCache(Cache):
    """Least Frequently Used (LFU) cache implementation."""

    class _Link:
        __slots__ = ("count", "keys", "next", "prev")

        def __init__(self, count: int) -> None:
            self.count = count
            self.keys: collections.OrderedDict[Any, None] = collections.OrderedDict()

        def __reduce__(self) -> tuple[type[LFUCache._Link], tuple[int], tuple[None, dict[str, collections.OrderedDict[Any, None]]]]:
            return LFUCache._Link, (self.count,), (None, {"keys": self.keys})

        def insert(self, next) -> None:
            self.next = next
            self.prev = prev = next.prev
            prev.next = next.prev = self

        def unlink(self) -> None:
            next = self.next
            prev = self.prev
            prev.next = next
            next.prev = prev

    def __init__(
        self,
        maxsize: float,
        getsizeof: collections.abc.Callable[[Any], float] | None = None,
    ) -> None:
        Cache.__init__(self, maxsize, getsizeof)
        self.__root = root = LFUCache._Link(0)  # sentinel
        root.prev = root.next = root
        self.__links: dict[Any, LFUCache._Link] = {}

    def __getitem__(self, key: Any, cache_getitem=Cache.__getitem__) -> Any:
        value = cache_getitem(self, key)
        if key in self.__links:  # __missing__ may not store the item
            self.__touch(key)
        return value

    def __setitem__(self, key: Any, value: Any, cache_setitem=Cache.__setitem__) -> None:
        cache_setitem(self, key, value)
        if key in self.__links:
            self.__touch(key)
            return
        root = self.__root
        link = root.next
        if link.count != 1:
            link = LFUCache._Link(1)
            link.next = root.next
            root.next = link.next.prev = link
            link.prev = root
        link.keys[key] = None
        self.__links[key] = link

    def __delitem__(
        self, key: _KT, cache_delitem=Cache.__delitem__
    ) -> None:
        cache_delitem(self, key)
        link = self.__links.pop(key)
        del link.keys[key]
        if not link.keys:
            link.unlink()

    def __copy__(self: _LFU) -> _LFU:
        copy = super().__copy__()
        copy.__root = root = LFUCache._Link(0)
        root.prev = root.next = root
        copy.__links = links = {}
        curr = self.__root.next
        while curr is not self.__root:
            link = LFUCache._Link(curr.count)
            link.keys = curr.keys.copy()
            link.insert(root)
            links.update(dict.fromkeys(link.keys, link))
            curr = curr.next
        return copy

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        root = self.__root
        root.prev = root.next = root
        links = set(self.__links.values())
        for link in sorted(links, key=lambda obj: obj.count):
            link.insert(root)

    def popitem(self) -> tuple[Any, Any]:
        """Remove and return the `(key, value)` pair least frequently used."""
        root = self.__root
        curr = root.next
        if curr is root:
            raise KeyError("%s is empty" % type(self).__name__) from None
        key = next(iter(curr.keys))  # least recently used key with the lowest use count
        value = Cache.__getitem__(self, key)
        del self[key]
        return (key, value)

    def clear(self) -> None:
        Cache.clear(self)
        root = self.__root
        root.prev = root.next = root
        self.__links.clear()

    def __touch(self, key: Any) -> None:
        """Increment use count."""
        link = self.__links[key]
        curr = link.next
        if curr.count != link.count + 1:
            if len(link.keys) == 1:
                link.count += 1
                return
            curr = LFUCache._Link(link.count + 1)
            curr.next = link.next
            link.next = curr.next.prev = curr
            curr.prev = link
        curr.keys[key] = None
        del link.keys[key]
        if not link.keys:
            link.unlink()
        self.__links[key] = curr


class LRUCache(Cache):
    """Least Recently Used (LRU) cache implementation."""

    def __init__(
        self,
        maxsize: float,
        getsizeof: collections.abc.Callable[[_V], float] | None = None,
    ) -> None:
        Cache.__init__(self, maxsize, getsizeof)
        self.__order: collections.OrderedDict[Any, None] = collections.OrderedDict()

    def __getitem__(
        self,
        key: _KT,
        cache_getitem: collections.abc.Callable[..., _V] = Cache.__getitem__,
    ) -> _V:
        value = cache_getitem(self, key)
        try:
            self.__order.move_to_end(key)
        except KeyError:  # __missing__ may not store the item
            pass
        return value

    def __setitem__(
        self, key: _KT, value: _V, cache_setitem=Cache.__setitem__
    ) -> None:
        cache_setitem(self, key, value)
        order = self.__order
        if key in order:
            order.move_to_end(key)
        else:
            order[key] = None

    def __delitem__(self, key: _KT, cache_delitem=Cache.__delitem__) -> None:
        cache_delitem(self, key)
        del self.__order[key]

    def __copy__(self) -> LRUCache:
        copy = super().__copy__()
        copy.__order = self.__order.copy()
        return copy

    def popitem(self) -> tuple[_KT, _V]:
        """Remove and return the `(key, value)` pair least recently used."""
        try:
            key = next(iter(self.__order))
        except StopIteration:
            raise KeyError("%s is empty" % type(self).__name__) from None
        else:
            value = Cache.__getitem__(self, key)
            del self[key]
            return (key, value)

    def clear(self) -> None:
        Cache.clear(self)
        self.__order.clear()


class RRCache(Cache):
    """Random Replacement (RR) cache implementation."""

    def __init__(
        self,
        maxsize: float,
        choice: collections.abc.Callable[
            [collections.abc.Sequence[Any]], Any
        ] = random.choice,
        getsizeof: collections.abc.Callable[[_V], float] | None = None,
    ) -> None:
        Cache.__init__(self, maxsize, getsizeof)
        self.__choice = choice
        self.__index: dict[Any, int] = {}
        self.__keys: list[Any] = []

    def __copy__(self: _RR) -> _RR:
        copy = super().__copy__()
        copy.__index = self.__index.copy()
        copy.__keys = self.__keys.copy()
        return copy

    @property
    def choice(
        self,
    ) -> collections.abc.Callable[[collections.abc.Sequence[Any]], Any]:
        """The `choice` function used by the cache."""
        return self.__choice

    def __setitem__(
        self, key: _KT, value: _V, cache_setitem=Cache.__setitem__
    ) -> None:
        cache_setitem(self, key, value)
        if key not in self.__index:
            self.__index[key] = len(self.__keys)
            self.__keys.append(key)

    def __delitem__(self, key: _KT, cache_delitem=Cache.__delitem__) -> None:
        cache_delitem(self, key)
        index = self.__index.pop(key)
        if index != len(self.__keys) - 1:
            last = self.__keys[-1]
            self.__keys[index] = last
            self.__index[last] = index
        self.__keys.pop()

    def popitem(self) -> tuple[_KT, _V]:
        """Remove and return a random `(key, value)` pair."""
        keys = self.__keys
        if not keys:
            raise KeyError("%s is empty" % type(self).__name__) from None
        key = self.__choice(keys)
        value = Cache.__getitem__(self, key)
        del self[key]
        return (key, value)

    def clear(self) -> None:
        Cache.clear(self)
        self.__index.clear()
        del self.__keys[:]


class _TimedCache(Cache):
    """Base class for time-aware cache implementations."""

    class _Timer:
        def __init__(self, timer: collections.abc.Callable[[], Any]) -> None:
            self.__timer = timer
            self.__nesting = 0

        def __call__(self) -> Any:
            if self.__nesting == 0:
                return self.__timer()
            else:
                return self.__time

        def __enter__(self) -> Any:
            if self.__nesting == 0:
                self.__time = time = self.__timer()
            else:
                time = self.__time
            self.__nesting += 1
            return time

        def __exit__(self, *exc):
            self.__nesting -= 1

        def __copy__(self):
            return _TimedCache._Timer(self.__timer)

        def __deepcopy__(self, memo):
            # otherwise __getattr__ forwards to the timer's own __deepcopy__
            import copy

            return _TimedCache._Timer(copy.deepcopy(self.__timer, memo))

        def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
            return _TimedCache._Timer, (self.__timer,)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.__timer, name)

    def __init__(self, maxsize, timer, getsizeof=None):
        Cache.__init__(self, maxsize, getsizeof)
        self.__timer = _TimedCache._Timer(timer)

    def __copy__(self):
        copy = super().__copy__()
        copy.__timer = self.__timer.__copy__()
        return copy

    def __repr__(self, cache_repr=Cache.__repr__):
        with self.__timer as time:
            self.expire(time)
            return cache_repr(self)

    def __len__(self, cache_len=Cache.__len__) -> int:
        with self.__timer as time:
            self.expire(time)
            return cache_len(self)

    @property
    def currsize(self) -> float:
        with self.__timer as time:
            self.expire(time)
            return super().currsize

    @property
    def timer(self) -> _TimedCache._Timer:
        """The timer function used by the cache."""
        return self.__timer

    def get(self, *args: Any, **kwargs: Any) -> _V | _T | None:
        with self.__timer:
            return Cache.get(self, *args, **kwargs)

    def pop(self, *args: Any, **kwargs: Any) -> _V | _T | object:
        with self.__timer:
            return Cache.pop(self, *args, **kwargs)

    def setdefault(self, *args: Any, **kwargs: Any) -> _V | _T | None:
        with self.__timer:
            return Cache.setdefault(self, *args, **kwargs)

    def clear(self) -> None:
        # Subclasses must override this to also reset their own
        # time-tracking structures.  We do not call expire() here,
        # since clear() should be O(1) regardless of cache contents.
        Cache.clear(self)

    def expire(self, time=None) -> None:  # pragma: no cover
        raise NotImplementedError


class TTLCache(_TimedCache):
    """LRU Cache implementation with per-item time-to-live (TTL) value."""

    class _Link:
        __slots__ = ("expires", "key", "next", "prev")

        def __init__(self, key: Any = None, expires: Any = None) -> None:
            self.key = key
            self.expires = expires

        def __reduce__(self) -> tuple[type[TTLCache._Link], tuple[Any, Any]]:
            return TTLCache._Link, (self.key, self.expires)

        def unlink(self) -> None:
            next = self.next
            prev = self.prev
            prev.next = next
            next.prev = prev

    def __init__(
        self,
        maxsize: float,
        ttl: Any,
        timer: collections.abc.Callable[[], Any] = time.monotonic,
        getsizeof: collections.abc.Callable[[_V], float] | None = None,
    ) -> None:
        _TimedCache.__init__(self, maxsize, timer, getsizeof)
        self.__root = root = TTLCache._Link()
        root.prev = root.next = root
        self.__links: collections.OrderedDict[Any, TTLCache._Link] = (
            collections.OrderedDict()
        )
        self.__ttl = ttl

    def __contains__(self, key: _KT) -> bool:
        try:
            link = self.__links[key]  # no reordering
        except KeyError:
            return False
        else:
            return self.timer() < link.expires

    def __getitem__(
        self,
        key: _KT,
        cache_getitem: collections.abc.Callable[..., _V] = Cache.__getitem__,
    ) -> _V:
        links = self.__links
        try:
            link = links[key]
        except KeyError:
            return cache_getitem(self, key)
        links.move_to_end(key)
        if self.timer() < link.expires:
            return cache_getitem(self, key)
        else:
            return self.__missing__(key)

    def __setitem__(
        self,
        key: _KT,
        value: _V,
        cache_setitem: collections.abc.Callable[..., None] = Cache.__setitem__,
    ) -> None:
        with self.timer as time:
            expires = time + self.__ttl
            self.expire(time)
            cache_setitem(self, key, value)
        links = self.__links
        link = links.get(key)
        if link is None:
            links[key] = link = TTLCache._Link(key)
        else:
            links.move_to_end(key)
            link.unlink()
        root = self.__root
        prev = root.prev
        if prev is not root and expires < prev.expires:
            # The timer went backwards.  Since expire() stops at the
            # first link that has not expired, no item may expire
            # before one that was set earlier.
            expires = prev.expires
        link.expires = expires
        # Append the link inline, which saves a method call.
        link.next = root
        link.prev = prev
        prev.next = root.prev = link

    def __delitem__(
        self,
        key: _KT,
        cache_delitem: collections.abc.Callable[..., None] = Cache.__delitem__,
    ) -> None:
        cache_delitem(self, key)
        link = self.__links.pop(key)
        link.unlink()
        if not (self.timer() < link.expires):
            raise KeyError(key)

    def __iter__(self) -> collections.abc.Iterator[_KT]:
        # Iterate over a snapshot of keys, in insertion order.  Inserting or
        # deleting items while iterating does not raise RuntimeError as for
        # dict, since items may also expire meanwhile.
        for key in list(Cache.__iter__(self)):
            # "freeze" time for iterator access
            with self.timer as time:
                link = self.__links.get(key)
                if link is not None and time < link.expires:
                    yield key

    def __copy__(self: _TTC) -> _TTC:
        copy = super().__copy__()
        copy.__root = root = TTLCache._Link()
        links = {}
        prev = root
        curr = self.__root.next
        while curr is not self.__root:
            links[curr.key] = link = TTLCache._Link(curr.key, curr.expires)
            link.prev = prev
            prev.next = link
            prev = link
            curr = curr.next
        prev.next = root
        root.prev = prev
        copy.__links = collections.OrderedDict(
            (key, links[key]) for key in self.__links
        )
        return copy

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        root = self.__root
        prev = root
        for link in sorted(self.__links.values(), key=lambda obj: obj.expires):
            link.prev = prev
            prev.next = link
            prev = link
        prev.next = root
        root.prev = prev
        self.expire(self.timer())

    @property
    def ttl(self) -> Any:
        """The time-to-live value of the cache's items."""
        return self.__ttl

    def expire(self, time: Any = None):
        """Remove expired items from the cache and return an iterable of the
        expired `(key, value)` pairs.

        """
        if time is None:
            time = self.timer()
        root = self.__root
        curr = root.next
        if curr is root or time < curr.expires:
            return []  # fast path: nothing has expired
        links = self.__links
        expired = []
        cache_delitem = Cache.__delitem__
        cache_getitem = Cache.__getitem__
        while curr is not root and not (time < curr.expires):
            expired.append((curr.key, cache_getitem(self, curr.key)))
            cache_delitem(self, curr.key)
            del links[curr.key]
            next = curr.next
            curr.unlink()
            curr = next
        return expired

    def popitem(self) -> tuple[_KT, _V]:
        """Remove and return the `(key, value)` pair least recently used that
        has not already expired.

        """
        with self.timer as time:
            self.expire(time)
            try:
                key = next(iter(self.__links))
            except StopIteration:
                raise KeyError("%s is empty" % type(self).__name__) from None
            else:
                value = Cache.__getitem__(self, key)
                del self[key]
                return (key, value)

    def clear(self) -> None:
        _TimedCache.clear(self)
        root = self.__root
        root.prev = root.next = root
        self.__links.clear()


class TLRUCache(_TimedCache):
    """Time-aware Least Recently Used (TLRU) cache implementation."""

    __HEAP_CLEANUP_FACTOR = 2  # clean up the heap if size > N * len(items)

    @functools.total_ordering
    class _Item:
        __slots__ = ("expires", "key", "removed")

        def __init__(self, key: Any = None, expires: Any = None) -> None:
            self.key = key
            self.expires = expires
            self.removed = False

        def __lt__(self, other: "TLRUCache._Item") -> bool:
            return self.expires < other.expires

    def __init__(
        self,
        maxsize: float,
        ttu: collections.abc.Callable[[Any, Any, Any], Any],
        timer: collections.abc.Callable[[], Any] = time.monotonic,
        getsizeof: collections.abc.Callable[[Any], float] | None = None,
    ) -> None:
        _TimedCache.__init__(self, maxsize, timer, getsizeof)
        self.__items: collections.OrderedDict[
            collections.abc.Hashable, TLRUCache._Item
        ] = collections.OrderedDict()
        self.__order: list[TLRUCache._Item] = []
        self.__ttu = ttu

    def __contains__(self, key: collections.abc.Hashable) -> bool:
        try:
            item = self.__items[key]  # no reordering
        except KeyError:
            return False
        else:
            return self.timer() < item.expires

    def __getitem__(
        self,
        key: collections.abc.Hashable,
        cache_getitem: collections.abc.Callable[..., Any] = Cache.__getitem__,
    ) -> Any:
        items = self.__items
        try:
            item = items[key]
        except KeyError:
            return cache_getitem(self, key)
        items.move_to_end(key)
        if self.timer() < item.expires:
            return cache_getitem(self, key)
        else:
            return self.__missing__(key)

    def __setitem__(
        self,
        key: _KT,
        value: _V,
        cache_setitem: collections.abc.Callable[..., None] = Cache.__setitem__,
    ) -> None:
        with self.timer as time:
            self.expire(time)
            expires = self.__ttu(key, value, time)
            if not (time < expires):
                # Updating an existing item with an already expired
                # one should remove the existing item.
                return self.__delitem(key)
            cache_setitem(self, key, value)
        # Removing an existing item would break the heap structure, so
        # only mark it as removed for now.
        items = self.__items
        item = items.get(key)
        if item is not None:
            item.removed = True
            items.move_to_end(key)
        items[key] = item = TLRUCache._Item(key, expires)
        heapq.heappush(self.__order, item)

    def __delitem__(
        self,
        key: _KT,
        cache_delitem: collections.abc.Callable[..., None] = Cache.__delitem__,
    ) -> None:
        with self.timer as time:
            # no self.expire() for performance reasons, e.g. when evicting [#67]
            cache_delitem(self, key)
        item = self.__items.pop(key)
        item.removed = True
        if not (time < item.expires):
            raise KeyError(key)

    def __iter__(self) -> collections.abc.Iterator[_KT]:
        # Iterate over a snapshot of keys, in insertion order.  Inserting or
        # deleting items while iterating does not raise RuntimeError as for
        # dict, since items may also expire meanwhile.
        for key in list(Cache.__iter__(self)):
            # "freeze" time for iterator access
            with self.timer as time:
                item = self.__items.get(key)
                if item is not None and time < item.expires:
                    yield key

    def __copy__(self) -> TLRUCache:
        copy = super().__copy__()
        items = {}
        for item in self.__order:
            items[item] = new = TLRUCache._Item(item.key, item.expires)
            new.removed = item.removed
        copy.__order = [items[item] for item in self.__order]
        copy.__items = collections.OrderedDict(
            (key, items[item]) for key, item in self.__items.items()
        )
        return copy

    @property
    def ttu(self) -> collections.abc.Callable[[Any, Any, Any], Any]:
        """The time-to-use function used by the cache."""
        return self.__ttu

    def expire(self, time: Any = None):
        """Remove expired items from the cache and return an iterable of the
        expired `(key, value)` pairs.

        """
        if time is None:
            time = self.timer()
        items = self.__items
        order = self.__order
        # clean up the heap if too many items are marked as removed
        if len(order) > len(items) * self.__HEAP_CLEANUP_FACTOR:
            self.__order = order = [item for item in order if not item.removed]
            heapq.heapify(order)
        if not order or (not order[0].removed and time < order[0].expires):
            return []  # fast path: nothing has expired
        expired = []
        cache_delitem = Cache.__delitem__
        cache_getitem = Cache.__getitem__
        while order and (order[0].removed or not (time < order[0].expires)):
            item = heapq.heappop(order)
            if not item.removed:
                expired.append((item.key, cache_getitem(self, item.key)))
                cache_delitem(self, item.key)
                del items[item.key]
        return expired

    def popitem(self) -> tuple[Any, Any]:
        """Remove and return the `(key, value)` pair least recently used that
        has not already expired.

        """
        with self.timer as time:
            self.expire(time)
            try:
                key = next(iter(self.__items))
            except StopIteration:
                raise KeyError("%s is empty" % type(self).__name__) from None
            else:
                value = Cache.__getitem__(self, key)
                del self[key]
                return (key, value)

    def clear(self) -> None:
        _TimedCache.clear(self)
        self.__items.clear()
        del self.__order[:]

    def __delitem(self, key: Any, cache_delitem=Cache.__delitem__) -> None:
        try:
            self.__items.pop(key).removed = True
        except KeyError:
            pass
        else:
            cache_delitem(self, key)


class CacheInfo(collections.namedtuple("CacheInfo", "hits misses maxsize currsize")):
    """Named tuple holding cache statistics."""

    __slots__ = ()

    @classmethod
    def _make_info(
        cls: type[CacheInfo],
        cache: collections.abc.Sized,
        hits: int,
        misses: int,
    ) -> CacheInfo:
        if isinstance(cache, Cache):
            return cls(hits, misses, cache.maxsize, cache.currsize)
        else:
            return cls(hits, misses, None, len(cache))


def cached(
    cache: Any,
    key: collections.abc.Callable[..., collections.abc.Hashable] = keys.hashkey,
    lock: _ContextManager[Any] | None = None,
    condition: _ContextManager[Any] | None = None,
    info: bool = False,
) -> collections.abc.Callable[[_F], _F]:
    """Decorator to wrap a function with a memoizing callable that saves
    results in a cache.

    """
    from ._cached import _wrapper

    if cache is None:  # unsupported since v8.0.0
        raise TypeError("cache must not be None")

    def decorator(func):
        make_info = CacheInfo._make_info if info else None
        return _wrapper(func, cache, key, lock, condition, make_info)

    return decorator


def cachedmethod(
    cache: collections.abc.Callable[[Any], collections.abc.MutableMapping[Any, Any]] | None,
    key: collections.abc.Callable[..., collections.abc.Hashable] | None = keys.methodkey,
    lock: collections.abc.Callable[[Any], _ContextManager[Any]] | None = None,
    condition: collections.abc.Callable[[Any], _ContextManager[Any]] | None = None,
    info: bool = False,
) -> collections.abc.Callable[[_F], _F]:
    """Decorator to wrap a method with a memoizing callable that saves
    results in a cache.

    """
    from ._cachedmethod import _wrapper

    if not callable(cache):
        raise TypeError("cache must be callable")

    def decorator(method):
        if not callable(method):
            raise TypeError(
                f"Cannot decorate {type(method).__name__!r} object with "
                "@cachedmethod: decorating class methods or properties is "
                "not supported"
            )
        make_info = CacheInfo._make_info if info else None
        return _wrapper(method, cache, key, lock, condition, make_info)

    return decorator
