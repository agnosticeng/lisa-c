import ast, os, subprocess, sys
sys.path.insert(0, "."); score = []
def t(name, fn):
    try: ok = bool(fn())
    except BaseException as e: ok = False; name += f" ({type(e).__name__}: {str(e)[:120]})"
    score.append(ok); print("ok  " if ok else "BAD ", name)
def eq(f, *cases):
    for *a, want in cases:
        have = f(*a)
        if have != want or type(have) is not type(want): raise AssertionError(f"{a!r}: {have!r}, not {want!r}")
    return True
def bad(f, *cases):
    for a in cases:
        a = a if isinstance(a, tuple) else (a,)
        try: have = f(*a)
        except ValueError: continue
        raise AssertionError(f"{a!r} gives {have!r}, not ValueError")
    return True
def F(mod, name): return getattr(__import__("formats." + mod, fromlist=["x"]), name)
I = lambda: F("ini", "parse_ini")
t("ini: basics", lambda: eq(I(), ("", {}), ("a=1\n[S One]\nB : x=y \nflag\n", {"": {"a": "1"}, "S One": {"b": "x=y", "flag": None}}), ("[a]\n[b]\n", {"a": {}, "b": {}})))
t("ini: comments", lambda: eq(I(), ("[s]\n ; c\n# d\nk = v ; w # z\n", {"s": {"k": "v ; w # z"}})))
t("ini: continuation and repeats", lambda: eq(I(), ("[s]\nk = a\n  b \n\tc\n[t]\nx=1\n[s]\nK=2\nj=3\n", {"s": {"k": "2", "j": "3"}, "t": {"x": "1"}}), ("[s]\nk = a\n  b \n\tc\n", {"s": {"k": "a\nb\nc"}})))
def ini_err():
    for text, n in (("a=1\n[s\n", "2"), ("[s]\n  x\n", "2")):
        try: I()(text); return False
        except ValueError as e:
            if n not in str(e): return False
    return True
t("ini: errors", ini_err)
C = lambda: F("csvline", "parse_csv")
t("csv: basics", lambda: eq(C(), ("", []), ("a,b\n", [["a", "b"]]), ("a, b\r\n\nc", [["a", " b"], [""], ["c"]]), (",\n", [["", ""]]), ("a;b", ";", [["a", "b"]])))
t("csv: quotes", lambda: eq(C(), ('"a,b","c""d"\n', [["a,b", 'c"d']]), ('"x\r\ny",z', [["x\r\ny", "z"]]), ('a"b,""\n', [['a"b', ""]])))
t("csv: errors", lambda: bad(C(), '"a', '"a"b,c', '"a" ,b'))
D = lambda: F("duration", "parse_duration")
t("duration: basics", lambda: eq(D(), ("1h30m", 5400), ("2d 4h", 187200), (" 1w ", 604800), ("0s", 0), ("-1m 5s", -65)))
t("duration: exact fractions", lambda: eq(D(), ("1.5h", 5400), ("0.1h", 360), ("1h 0.35m", 3621), ("0.7m", 42), ("1.1d", 95040)))
t("duration: errors", lambda: bad(D(), "", " ", "5", "h", "1.h", ".5h", "1 h", "1m1h", "1h1h", "1.5h30m", "0.5s", "1x", "--1s", "1.2.3h", "-", "+1s", "1H", "\u0661s"))
G = lambda: F("glob", "glob_match")
t("glob: * and ?", lambda: eq(G(), ("*.py", "a.py", True), ("*.py", "d/a.py", False), ("a?c", "abc", True), ("a?c", "a/c", False), ("*", "", False) if False else ("a*", "a", True), ("a.c", "abc", False), ("a+(b)", "a+(b)", True)))
t("glob: **", lambda: eq(G(), ("a/**/b", "a/b", True), ("a/**/b", "a/x/y/b", True), ("a/**", "a/x/y", True), ("a/**", "a", False), ("**/b", "b", True), ("**/b", "x/b", True), ("**", "a/b", True), ("a/**/b", "axb", False)))
t("glob: classes and escapes", lambda: eq(G(), ("[a-c]x", "bx", True), ("[!a-c]x", "bx", False), ("[!a-c]x", "dx", True), ("a[!b]c", "a/c", False), (r"\*", "*", True), (r"\*", "a", False), (r"[\]]", "]", True) if False else ("[ab]", "b", True)))
t("glob: dots", lambda: eq(G(), ("*", ".x", False), ("?x", ".x", False), (".*", ".x", True), ("a/*", "a/.x", False), ("**/b", ".g/b", False), ("a*", "a.b", True), ("**", "a/.x", False)))
t("glob: errors", lambda: bad(G(), ("[ab", "a"), ("a\\", "a")))
S = lambda: F("semver", "in_range")
t("semver: comparators", lambda: eq(S(), ("1.2.3", "1.2.3", True), ("1.2.3", ">=1.2.0 <1.3.0", True), ("1.3.0", ">=1.2.0 <1.3.0", False), ("1.10.0", ">1.9.0", True), ("2.0.0", "<1.0.0 || =2.0.0", True), ("1.2.3+b5", "=1.2.3", True)))
t("semver: ^ ~ x", lambda: eq(S(), ("1.9.0", "^1.2.3", True), ("2.0.0", "^1.2.3", False), ("0.2.9", "^0.2.3", True), ("0.3.0", "^0.2.3", False), ("0.0.4", "^0.0.3", False), ("1.2.9", "~1.2.3", True), ("1.3.0", "~1.2.3", False), ("1.2.7", "1.2.x", True), ("1.3.0", "1.2.x", False), ("1.9.9", "1.x", True), ("5.0.0", "*", True)))
t("semver: pre-releases", lambda: eq(S(), ("1.0.0-beta.11", ">1.0.0-beta.2", True), ("1.0.0-alpha", "<1.0.0", False), ("1.0.0-alpha.1", ">1.0.0-alpha <1.0.0", True), ("1.0.0-rc.1", ">=1.0.0-beta", True), ("1.0.1-rc.1", ">=1.0.0-beta", False), ("1.0.0-alpha.beta", ">1.0.0-alpha.1", True), ("1.0.0", ">1.0.0-rc.1", True), ("2.0.0-a", "*", False)))
t("semver: errors", lambda: bad(S(), ("1.2", "*"), ("01.2.3", "*"), ("1.2.3", ">=1.2.y"), ("1.2.3-01", "*"), ("v1.2.3", "*"), ("1.2.3", "=>1.0.0")))
Q = lambda: F("query", "parse_query")
t("query: basics", lambda: eq(Q(), ("", {}), ("?a=1&b", {"a": "1", "b": ""}), ("a=1&&a=2", {"a": "2"}), ("a=b=c", {"a": "b=c"}), ("x+y=%C3%A9+%2B", {"x y": "\u00e9 +"})))
t("query: nested", lambda: eq(Q(), ("a=1&b[]=2&b[]=3&c[x][y]=4", {"a": "1", "b": ["2", "3"], "c": {"x": {"y": "4"}}}), ("c[x]=1&c[y]=2", {"c": {"x": "1", "y": "2"}}), ("c[x][]=1&c[x][]=2", {"c": {"x": ["1", "2"]}}), ("a%5Bb%5D=1", {"a[b]": "1"})))
t("query: errors", lambda: bad(Q(), "a=1&a[]=2", "a[]=1&a[x]=2", "a[x]=1&a=2", "a=%", "a=%4", "a=%GG", "a=%FF", "a[x=1", "a]=1"))
def cli(*a, text=""):
    p = subprocess.run([sys.executable, "-m", "formats.cli", *a], input=text, capture_output=True, text=True); return p.returncode, p.stdout, bool(p.stderr.strip())
import json
def ok(r, want): return r[0] == 0 and r[1].count("\n") == 1 and json.loads(r[1]) == want
t("cli", lambda: ok(cli("ini", text="a=1"), {"": {"a": "1"}}) and ok(cli("csv", text="a,b"), [["a", "b"]]) and ok(cli("query", text="a=1"), {"a": "1"}) and ok(cli("duration", "1m"), 60) and ok(cli("glob", "*.c", "a.c"), True) and ok(cli("semver", "1.2.3", "^1.0.0"), True))
t("cli: errors", lambda: cli("duration", "zz") == (2, "", True) and cli("csv", text='"a') == (2, "", True))
for n in ("ini", "csvline", "duration", "glob", "semver", "query"):
    t(f"{n}: imports and tests", lambda: {a.name for x in ast.walk(ast.parse(open(f"formats/{n}.py").read())) if isinstance(x, ast.Import) for a in x.names} <= {"re"} and not [x for x in ast.walk(ast.parse(open(f"formats/{n}.py").read())) if isinstance(x, ast.ImportFrom) and x.module != "re" and not x.level] and subprocess.run([sys.executable, "-m", "unittest", f"tests/test_{n}.py"], env={**os.environ, "PYTHONPATH": "."}, capture_output=True).returncode == 0)
print(f"score {sum(score)}/{len(score)}"); sys.exit(0 if all(score) else 1)
