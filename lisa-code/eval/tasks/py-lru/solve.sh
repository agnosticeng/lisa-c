cat > cache.py <<'PY'
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity):
        if capacity < 1: raise ValueError("capacity")
        self.capacity, self.d = capacity, OrderedDict()
    def get(self, key, default=None):
        if key not in self.d: return default
        self.d.move_to_end(key); return self.d[key]
    def put(self, key, value):
        if key in self.d: self.d.move_to_end(key)
        self.d[key] = value
        if len(self.d) > self.capacity: self.d.popitem(last=False)
    def __len__(self): return len(self.d)
    def __contains__(self, key): return key in self.d
PY
cat > test_cache.py <<'PY'
import unittest
from cache import LRUCache
class T(unittest.TestCase):
    def test_evict(self):
        c = LRUCache(1); c.put(1, 1); c.put(2, 2); self.assertIsNone(c.get(1))
PY
