import os, sys, unittest
sys.path.insert(0, os.path.join(os.getcwd(), "src"))
from inventory import Inventory

class H(unittest.TestCase):
    def test_accumulate_and_total(self):
        inv = Inventory(); inv.add("a", 2, 1.5); inv.add("a", 2, 1.5); inv.add("b", 1, 4.0)
        self.assertEqual(inv.total_value(), 10.0)
    def test_partial_remove(self):
        inv = Inventory(); inv.add("a", 5, 1.0); inv.remove("a", 2)
        self.assertEqual(inv.items["a"]["qty"], 3)
    def test_remove_all(self):
        inv = Inventory(); inv.add("a", 5, 1.0); inv.remove("a", 5)
        self.assertNotIn("a", inv.items)
    def test_missing(self):
        inv = Inventory(); inv.add("a", 1, 1.0)
        with self.assertRaises(KeyError): inv.remove("zzz", 1)
        self.assertEqual(inv.items, {"a": {"qty": 1, "price": 1.0}})
    def test_not_enough(self):
        inv = Inventory(); inv.add("a", 2, 1.0)
        with self.assertRaises(ValueError): inv.remove("a", 3)
        self.assertEqual(inv.items["a"]["qty"], 2)

if __name__ == "__main__":
    unittest.main()
