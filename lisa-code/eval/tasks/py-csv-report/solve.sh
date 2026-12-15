cat > report.py <<'PY'
import csv, sys
tot, skipped = {}, 0
with open(sys.argv[1], newline="") as f:
    for r in csv.DictReader(f):
        try: a = float(r["amount"])
        except ValueError: skipped += 1; continue
        tot[r["region"]] = tot.get(r["region"], 0) + a
for k, v in sorted(tot.items(), key=lambda kv: (-kv[1], kv[0])): print(f"{k}: {v:.2f}")
print(f"TOTAL: {sum(tot.values()):.2f}")
if skipped: print(f"skipped {skipped} rows", file=sys.stderr)
PY
