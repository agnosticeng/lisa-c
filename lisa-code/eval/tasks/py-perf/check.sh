set -e
# the slow version takes minutes: cap it
perl -e 'alarm 60; exec @ARGV' python3 "$1/hidden/test_hidden.py"
