set -e
python3 -m unittest discover -s tests
python3 "$1/hidden/test_hidden.py"
# the agent added tests for the errors
grep -Eq "KeyError" tests/*.py && grep -Eq "ValueError" tests/*.py
