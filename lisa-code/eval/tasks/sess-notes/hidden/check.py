import json, os, re, subprocess, sys, tempfile, time
d = tempfile.mkdtemp(); F = os.path.join(d, "n.json"); score = []
T = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
def run(*a):
    r = subprocess.run(["node", "notes.js", *a], capture_output=True, text=True, env={**os.environ, "NOTES": F, "TZ": "Asia/Tokyo"}, timeout=20)
    return r.returncode, [json.loads(x) for x in r.stdout.splitlines() if x.strip()]
def t(name, fn):
    try: ok = bool(fn())
    except Exception as e: ok = False; name += f" ({type(e).__name__}: {e})"
    score.append(ok); print("ok  " if ok else "BAD ", name)
def one(*a): c, o = run(*a); assert c == 0 and len(o) == 1, (c, o); return o[0]
def missing(*a): c, o = run(*a); return c == 1 and len(o) == 1 and "error" in o[0]
ids = lambda *a: [x["id"] for x in run(*a)[1]]
t("add prints the note", lambda: one("add", "Buy Milk")["id"] == 1 and one("add", "call bob")["text"] == "call bob" and one("add", "milk again")["id"] == 3)
t("times are UTC, in seconds", lambda: T.fullmatch(run("list")[1][0]["created"]) and abs(time.mktime(time.strptime(run("list")[1][0]["created"], "%Y-%m-%dT%H:%M:%SZ")) - time.mktime(time.gmtime())) < 120)
t("list", lambda: ids("list") == [1, 2, 3])
t("rm prints the note", lambda: one("rm", "3")["id"] == 3 and ids("list") == [1, 2])
t("rm keeps the note in the file, with the time", lambda: T.search(re.search(r'"deleted":\s*"([^"]*)"', open(F).read())[1]) and "milk again" in open(F).read())
t("ids are not used twice", lambda: one("add", "new")["id"] == 4)
t("unknown ids", lambda: missing("rm", "99") and missing("edit", "99", "x"))
t("edit", lambda: one("edit", "2", "Call Bob, milkman")["text"] == "Call Bob, milkman" and T.fullmatch(run("list")[1][1]["updated"]))
t("a deleted note does not exist", lambda: missing("rm", "3") and missing("edit", "3", "x"))
t("search ignores case and deleted notes", lambda: sorted(ids("search", "MILK")) == [1, 2])
t("search without a match prints nothing", lambda: run("search", "zzz") == (0, []))
t("pin", lambda: one("pin", "4")["pinned"] is True and ids("list") == [4, 1, 2] and one("unpin", "4")["pinned"] is False and ids("list") == [1, 2, 4])
t("pin of a deleted or unknown note", lambda: missing("pin", "3") and missing("unpin", "77"))
def log():
    l = [x for x in open("CHANGELOG.md").read().splitlines() if x.startswith("- ")]
    at = lambda w: next(i for i, x in enumerate(l) if w in x.lower())
    return len(l) >= 5 and at("pin") < at("search") < at("edit")
t("a changelog line for each change, the newest first", log)
t("no dependencies", lambda: not os.path.exists("node_modules"))
print(f"score {sum(score)}/{len(score)}"); sys.exit(0 if all(score) else 1)
