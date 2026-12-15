set -e
rm -f calc; make >/dev/null
t() { [ "$(./calc "$1")" = "$2" ] || { echo "calc '$1' = $(./calc "$1") want $2"; exit 1; }; }
t "2+3*4" 14
t "10-4-3" 3
t "100/10/5" 2
t "-(2+3)*-2" 10
t " ( 1 + 2 ) * ( 3 + 4 ) " 21
t "2*(3+(4-1))*2" 24
t "7-2*3+8/4" 3
t "--3" 3
./calc "1/0" 2> err.txt && exit 1; grep -q "error: division by zero" err.txt
./calc "2+*3" 2> err.txt && exit 1; grep -q "error: syntax" err.txt
./calc "(1+2" 2> err.txt && exit 1; grep -q "error: syntax" err.txt
./calc "1+2)" 2> err.txt && exit 1; grep -q "error: syntax" err.txt
