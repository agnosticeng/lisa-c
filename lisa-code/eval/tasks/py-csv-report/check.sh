set -e
python3 report.py "$1/hidden/h.csv" > out.txt 2> err.txt
printf 'North: 15.50\nZed: 15.50\nWest: 10.00\nEast: 5.50\nTOTAL: 46.50\n' > want.txt
diff want.txt out.txt
grep -q "skipped 2 rows" err.txt
python3 report.py sales.csv | tail -1 | grep -q "TOTAL: 415.75"
