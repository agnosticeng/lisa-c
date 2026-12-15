cp -R "$1/solution/." .
cat >> tests/test_inventory.py <<'PY'

class E(unittest.TestCase):
    def test_errors(self):
        inv = Inventory(); inv.add("a", 1, 1.0)
        with self.assertRaises(KeyError): inv.remove("b", 1)
        with self.assertRaises(ValueError): inv.remove("a", 2)
PY
