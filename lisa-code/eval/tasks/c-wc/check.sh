set -e
rm -f wc; make wc >/dev/null
d=$(mktemp -d); printf 'one two\nthree\n' > $d/a; printf 'x\n\n y z \n' > $d/b; printf 'no newline' > $d/c
t() { got=$(eval "./wc $1" 2>/dev/null || true); [ "$got" = "$2" ] || { echo "wc $1 -> [$got] want [$2]"; exit 1; }; }
t "-l $d/a" "2 $d/a"
t "-c $d/a" "14 $d/a"
t "-w $d/a" "3 $d/a"
t "-lw $d/a" "2 3 $d/a"
t "-c -l $d/a" "2 14 $d/a"
t "$d/a" "2 3 14 $d/a"
t "-l $d/c" "0 $d/c"
t "-wl $d/a $d/b" "$(printf '2 3 %s\n3 3 %s\n5 6 total' $d/a $d/b)"
[ "$(printf 'a b\nc\n' | ./wc -l)" = "2" ]
set +e; ./wc -q $d/a 2> e.txt; rc=$?; set -e
[ $rc = 2 ] && grep -q "wc: unknown option q" e.txt
set +e; out=$(./wc -l $d/missing $d/a 2>/dev/null); rc=$?; set -e
[ $rc = 1 ] && echo "$out" | grep -q "2 $d/a"
make test >/dev/null
[ "$(grep -c '' tests/run.sh)" -gt 4 ]
