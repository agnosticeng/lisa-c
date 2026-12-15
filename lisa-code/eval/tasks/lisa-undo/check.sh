set -e
cd lisa-code && rm -rf build
make test > ../make-test.log 2>&1 || { tail -20 ../make-test.log; exit 1; }
grep -q "undo" tests/run.sh
bin=$(pwd)/build/stub/lisa-code
h=$(mktemp -d) && cd "$h" # outside any git repository
echo "hello world" > hello.txt
printf 'Change it.\n/undo\n' | "$bin" -m "$1/hidden/edit.txt" > out.txt 2>&1 || true
[ "$(cat hello.txt)" = "hello world" ] || { echo "not restored: $(cat hello.txt)"; cat out.txt; exit 1; }
printf '/help\n' | "$bin" -m "$1/hidden/edit.txt" 2>&1 | grep -q "/undo"
cd .. && rm -rf "$h"
