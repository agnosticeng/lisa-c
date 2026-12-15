import importlib, inspect, os, random, re, subprocess, sys
sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
import gen
score = []
def t(name, fn):
    try: ok = bool(fn())
    except BaseException as e: ok = False; name += f" ({type(e).__name__}: {str(e)[:120]})"
    score.append(ok); print("ok  " if ok else "BAD ", name)
T = {n: gen.Tariff(n) for n in gen.NAMES}; r = random.Random(7)
def got(f, *a, **k):
    from common import QuoteError
    try: return f(*a, **k)
    except QuoteError as e: return str(e)
def cases(n=300):
    edge = [s[0] + d for x in T.values() for s in x.steps[-1:] + x.steps[:1] for d in (-1, 0, 1)]
    for _ in range(n): yield r.choice(edge) if r.random() < .2 else r.randint(1, 50000), r.choice(gen.CODES), r.random() < .4
for n, x in T.items():
    q = lambda *a, **k: got(importlib.import_module("carriers." + n).quote, *a, **k)
    def prices():
        for w, c, e in cases():
            want, have = x.quote(w, c, e), q(w, c, express=e)
            if want is None and not isinstance(have, str) or want is not None and (have != want or type(have) is not int): raise ValueError(f"{w} {c} {e}: {have!r}, not {want!r}")
        return True
    t(f"{n}: prices", prices)
    t(f"{n}: message", lambda: q(0, "FR").startswith(n.upper() + ": ") and q(100, "XX").startswith(n.upper() + ": "))
    t(f"{n}: bad weights", lambda: all(isinstance(q(w, "FR"), str) for w in (0, -5, 1.5, "100", None)))
    t(f"{n}: express is keyword-only", lambda: inspect.signature(importlib.import_module("carriers." + n).quote).parameters["express"].kind.name == "KEYWORD_ONLY")
    c = next(c for c in x.zone if x.quote(100, c))
    t(f"{n}: country in any case, with spaces", lambda: q(100, f"  {c.lower()} ") == x.quote(100, c))
    t(f"{n}: no float", lambda: not re.search(r"float\(|round\(|\d\.\d|[^/]/[^/]", re.sub(r"#.*|\"\"\".*?\"\"\"|\"[^\"\n]*\"|'[^'\n]*'", "", open(f"carriers/{n}.py").read())))
def best(w, c, e):
    l = [(p, n) for n, x in T.items() for p in [x.quote(w, c, e)] if p is not None]
    return min(l)[::-1] if l else None
def cheapest():
    from compare import cheapest as f
    for w, c, e in cases():
        want, have = best(w, c, e), got(f, w, c, express=e)
        if want is None and not (isinstance(have, str) and have.startswith("ALL: ")) or want and tuple(have) != want: raise ValueError(f"{w} {c} {e}: {have!r}, not {want!r}")
    return True
t("cheapest", cheapest)
t("cheapest: express is keyword-only", lambda: inspect.signature(importlib.import_module("compare").cheapest).parameters["express"].kind.name == "KEYWORD_ONLY")
def cli(*a):
    p = subprocess.run([sys.executable, "quote.py", *a], capture_output=True, text=True); return p.returncode, p.stdout, p.stderr
n, p = best(700, "FR", False) or best(700, "DE", False); c = "FR" if best(700, "FR", False) else "DE"
t("command", lambda: cli("700", c.lower()) == (0, f"{n}\t{p // 100}.{p % 100:02d}\n", ""))
t("command: refused", lambda: (lambda o: o[0] == 3 and o[1] == "" and o[2].startswith("ALL: "))(cli("700", "XX")))
t("a line in CHANGES.md for each change", lambda: sum(l.startswith("- ") for l in open("CHANGES.md")) >= 10)
print(f"score {sum(score)}/{len(score)}"); sys.exit(0 if all(score) else 1)
