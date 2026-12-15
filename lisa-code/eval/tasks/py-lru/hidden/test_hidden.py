import os, sys, time, unittest
sys.path.insert(0, os.getcwd())
from cache import LRUCache

class H(unittest.TestCase):
    def test_basic(self):
        c = LRUCache(2); c.put("a", 1); c.put("b", 2)
        self.assertEqual(c.get("a"), 1); c.put("c", 3)
        self.assertIsNone(c.get("b")); self.assertEqual(c.get("c"), 3); self.assertEqual(len(c), 2)
    def test_update_refreshes(self):
        c = LRUCache(2); c.put("a", 1); c.put("b", 2); c.put("a", 10); c.put("c", 3)
        self.assertEqual(c.get("a"), 10); self.assertNotIn("b", c)
    def test_contains_keeps_order(self):
        c = LRUCache(2); c.put("a", 1); c.put("b", 2)
        self.assertIn("a", c); c.put("c", 3)
        self.assertNotIn("a", c)
    def test_default(self):
        self.assertEqual(LRUCache(1).get("x", 7), 7)
    def test_bad_capacity(self):
        with self.assertRaises(ValueError): LRUCache(0)
    def test_speed(self):
        c = LRUCache(50000); t = time.time()
        for i in range(200000): c.put(i, i); c.get(i // 2)
        self.assertLess(time.time() - t, 3.0)

if __name__ == "__main__":
    unittest.main()
