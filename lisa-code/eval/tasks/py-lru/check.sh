set -e
python3 "$1/hidden/test_hidden.py"
[ -f test_cache.py ] && python3 -m unittest test_cache
