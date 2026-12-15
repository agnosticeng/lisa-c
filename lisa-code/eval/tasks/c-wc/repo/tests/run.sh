set -e
printf 'one two\nthree\n' > /tmp/wc_a.txt
[ "$(./wc -w /tmp/wc_a.txt)" = "3 /tmp/wc_a.txt" ]
echo PASS
