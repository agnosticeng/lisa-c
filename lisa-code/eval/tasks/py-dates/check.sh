set -e
git diff --quiet HEAD -- tests/
python3 -m unittest discover -s tests
python3 "$1/hidden/test_hidden.py"
