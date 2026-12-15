set -e
! grep -rn "calc_total" --include='*.py' .
python3 -m unittest discover -s tests
python3 -c "import shop.pricing as p; assert hasattr(p, 'compute_total') and not hasattr(p, 'calc_total')"
grep -q "compute_total" tests/test_shop.py
