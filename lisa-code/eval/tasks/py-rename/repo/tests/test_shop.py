import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shop.cart import Cart
from shop.invoice import invoice_lines
from shop.pricing import calc_total
from shop.report import daily

class T(unittest.TestCase):
    def test_total(self):
        self.assertEqual(calc_total([(2.0, 3)], 0.1), 6.6)
    def test_cart(self):
        c = Cart(); c.add(1.5, 2); self.assertEqual(c.total(), 3.0)
    def test_invoice(self):
        self.assertEqual(invoice_lines([(2.0, 1)], 0.0)[-1], "total: 2.00")
    def test_daily(self):
        c = Cart(); c.add(4.0); self.assertEqual(daily([c]), [4.0])

if __name__ == "__main__":
    unittest.main()
