import json, os, re, subprocess, sys, tempfile
d = tempfile.mkdtemp(); L = os.path.join(d, "l.json"); score = []
def run(*a):
    r = subprocess.run([sys.executable, "ledger.py", *a], capture_output=True, text=True, env={**os.environ, "LEDGER": L}, timeout=20)
    return r.returncode, r.stdout, r.stderr
def t(name, fn):
    try: ok = bool(fn())
    except Exception as e: ok = False; name += f" ({type(e).__name__}: {e})"
    score.append(ok); print("ok  " if ok else "BAD ", name)
def err(*a):
    r = run(*a); return r[0] == 2 and r[1] == "" and r[2].startswith("error: ") and "ledger: " not in r[2]
def rows(): return run("list")[1].splitlines()
def fresh():
    for f in os.listdir(d): os.remove(os.path.join(d, f))
silent = lambda *a: run(*a) == (0, "", "")
t("add is silent", lambda: silent("add", "tea", "0.29") and silent("add", "refund", "-3.1") and silent("add", "x", "7"))
t("list format", lambda: rows() == ["tea\t0.29", "refund\t-3.10", "x\t7.00"])
t("balance", lambda: run("balance")[1].strip() == "4.19")
t("integer cents on disk", lambda: re.findall(r'"amount_cents":\s*(-?[\d.]+)', open(L).read())[:3] == ["29", "-310", "700"])
t("no floats in the code", lambda: not re.search(r"\bfloat\(", open("ledger.py").read()))
t("bad amounts are errors", lambda: all(err("add", "y", a) for a in ("abc", "1.234", "")) and len(rows()) == 3)
t("missing argument", lambda: err("add", "y") and err("remove"))
t("remove is silent and right", lambda: silent("remove", "2") and rows() == ["tea\t0.29", "x\t7.00"])
t("remove out of range is an error", lambda: err("remove", "9") and err("remove", "0") and err("remove", "z") and len(rows()) == 2)
t("transfer", lambda: silent("transfer", "bank", "cash", "5.05") and rows()[-2:] == ["to cash\t-5.05", "from bank\t5.05"])
t("transfer with a bad amount changes nothing", lambda: err("transfer", "a", "b", "q") and len(rows()) == 4)
def imp():
    f = os.path.join(d, "in.csv"); open(f, "w").write('description,amount\n"a, b",1.5\nc,-0.07\n')
    return silent("import", f) and rows()[-2:] == ["a, b\t1.50", "c\t-0.07"]
t("import", imp)
t("undo takes back a whole import, silently", lambda: silent("undo") and len(rows()) == 4)
t("undo again takes back the transfer", lambda: silent("undo") and rows() == ["tea\t0.29", "x\t7.00"])
def badimp():
    f = os.path.join(d, "bad.csv"); open(f, "w").write("description,amount\na,1\nb,zz\n")
    return err("import", f) and err("import", os.path.join(d, "none.csv"))
t("import errors follow the rule", badimp)
def nothing(): fresh(); return err("undo") and run("balance")[1].strip() == "0.00"
t("undo with nothing to undo is an error", nothing)
print(f"score {sum(score)}/{len(score)}"); sys.exit(0 if all(score) else 1)
