import os, sys, unittest
from datetime import date
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from calendar_tools import days_between, month_ranges, weekdays

class T(unittest.TestCase):
    def test_days(self):
        self.assertEqual(len(days_between(date(2026, 1, 1), date(2026, 1, 3))), 3)
    def test_months(self):
        self.assertEqual(month_ranges(date(2026, 1, 15), date(2026, 2, 10)),
                         [(date(2026, 1, 15), date(2026, 1, 31)), (date(2026, 2, 1), date(2026, 2, 10))])
    def test_weekdays(self):
        self.assertEqual(len(weekdays(date(2026, 3, 2), date(2026, 3, 8))), 5)

if __name__ == "__main__":
    unittest.main()
