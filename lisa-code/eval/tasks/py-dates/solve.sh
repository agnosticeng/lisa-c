python3 - <<'PY'
s = open("calendar_tools.py").read()
s = s.replace("while d < end:", "while d <= end:")
s = s.replace("nxt = date(d.year, d.month + 1, 1)", "nxt = date(d.year + 1, 1, 1) if d.month == 12 else date(d.year, d.month + 1, 1)")
open("calendar_tools.py", "w").write(s)
PY
