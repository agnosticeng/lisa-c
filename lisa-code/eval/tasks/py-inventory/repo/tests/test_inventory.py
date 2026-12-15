import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from inventory import Inventory

class T(unittest.TestCase):
    def test_add_accumulates(self):
        inv = Inventory(); inv.add("a", 2, 1.0); inv.add("a", 3, 1.0)
        self.assertEqual(inv.items["a"]["qty"], 5)

    def test_remove_to_zero_deletes(self):
        inv = Inventory(); inv.add("a", 2, 1.0); inv.remove("a", 2)
        self.assertNotIn("a", inv.items)

    def test_total(self):
        inv = Inventory(); inv.add("a", 2, 1.5); inv.add("b", 1, 4.0)
        self.assertEqual(inv.total_value(), 7.0)

if __name__ == "__main__":
    unittest.main()
