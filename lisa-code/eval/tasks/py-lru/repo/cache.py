"""A least-recently-used cache."""


class LRUCache:
    """Holds at most `capacity` entries.

    get(key, default=None) returns the value and marks the key as most recently used.
    put(key, value) inserts or updates; when full, it evicts the least recently used key first.
    len(cache) is the number of entries; `key in cache` tests membership without changing the order.
    A capacity below 1 raises ValueError.
    """

    def __init__(self, capacity):
        raise NotImplementedError

    def get(self, key, default=None):
        raise NotImplementedError

    def put(self, key, value):
        raise NotImplementedError
