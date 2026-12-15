import os, sys, unittest
from datetime import date
sys.path.insert(0, os.getcwd())
from calendar_tools import days_between, month_ranges, weekdays

class H(unittest.TestCase):
    def test_same_day(self):
        self.assertEqual(days_between(date(2026, 5, 5), date(2026, 5, 5)), [date(2026, 5, 5)])
    def test_reversed(self):
        self.assertEqual(days_between(date(2026, 5, 6), date(2026, 5, 5)), [])
    def test_year_end(self):
        self.assertEqual(month_ranges(date(2025, 12, 20), date(2026, 1, 5)),
                         [(date(2025, 12, 20), date(2025, 12, 31)), (date(2026, 1, 1), date(2026, 1, 5))])
    def test_november(self):
        self.assertEqual(month_ranges(date(2026, 11, 1), date(2026, 12, 31))[-1], (date(2026, 12, 1), date(2026, 12, 31)))
    def test_weekend_end(self):
        self.assertEqual(weekdays(date(2026, 3, 6), date(2026, 3, 9)), [date(2026, 3, 6), date(2026, 3, 9)])

if __name__ == "__main__":
    unittest.main()
