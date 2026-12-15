set -e
cd lisa-code && rm -rf build
make test > ../make-test.log 2>&1 || { tail -20 ../make-test.log; exit 1; }
grep -qi "director" src/tools.c
bin=$(pwd)/build/stub/lisa-code
h=$(mktemp -d) && cd "$h"
mkdir -p box/sub box/.git2 && touch box/b.txt box/a.txt box/.hidden
"$bin" -m "$1/hidden/readdir.txt" --trace trace.txt -p "List box." > out.txt 2>&1 || { cat out.txt; exit 1; }
python3 - <<'PY'
t = open("trace.txt").read()
r = t.split("=== main tool result", 1)[1].split("\n===", 1)[0]
lines = [l.strip() for l in r.strip().splitlines()[1:]]
want = [".git2/", ".hidden", "a.txt", "b.txt", "sub/", "5 entries"]
# allow a header line before the entries
assert [l for l in lines if l] [-6:] == want, lines
PY
