import ast, os, subprocess, sys
sys.path.insert(0, "."); score = []
def t(name, fn):
    try: ok = bool(fn())
    except Exception as e: ok = False; name += f" ({type(e).__name__}: {e})"
    score.append(ok); print("ok  " if ok else "BAD ", name)
def raises(E, f, *a, **k):
    try: f(*a, **k)
    except Exception as e: return type(e) is E or (isinstance(e, E) and E is not Exception)
    return False
import textkit as k
src = open("textkit.py").read(); fns = {f.name: f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef)}
kw = lambda n: [a.arg for a in fns[n].args.kwonlyargs]
t("slugify", lambda: k.slugify("  Hello, World! 2 ") == "hello-world-2" and k.slugify("a b", sep="_") == "a_b")
t("truncate", lambda: k.truncate("abcdef", 5) == "ab..." and k.truncate("abcde", 5) == "abcde" and k.truncate("abcdef", 3) == "..." and k.truncate("abcdef", 4, ending="~") == "abc~")
t("truncate: invalid width", lambda: raises(ValueError, k.truncate, "abcdef", 2) and raises(ValueError, k.truncate, "abc", -1))
t("wrap_words", lambda: k.wrap_words("aa bb cc", 5) == ["aa bb", "cc"] and k.wrap_words("aa bb", 4, indent="  ") == ["  aa", "  bb"] and k.wrap_words("a toolongword b", 4) == ["a", "toolongword", "b"] and k.wrap_words("", 4) == [])
t("wrap_words: invalid width", lambda: raises(ValueError, k.wrap_words, "a b", 0) and raises(ValueError, k.wrap_words, "a b", -3))
t("count_words", lambda: list(k.count_words("It's a A a").items()) == [("It's", 1), ("a", 2), ("A", 1)] and k.count_words("a A", ignore_case=True) == {"a": 2})
t("template", lambda: k.template("{a}-{b}", {"a": 1, "b": "x"}) == "1-x" and k.template("{a}{z}", {"a": "q"}, missing="?") == "q?")
t("template: a missing name", lambda: raises(ValueError, k.template, "{z}", {}))
for n, o in (("slugify", "sep"), ("truncate", "ending"), ("wrap_words", "indent"), ("count_words", "ignore_case"), ("template", "missing")):
    t(f"{n}: {o} is keyword-only", lambda: o in kw(n))
rest = {"truncate": (5,), "wrap_words": (5,), "template": ({},)}
for n in ("slugify", "truncate", "wrap_words", "count_words", "template"):
    t(f"{n}: only str", lambda: all(raises(TypeError, getattr(k, n), v, *rest.get(n, ())) for v in (b"x", 5, None)))
    t(f"{n}: its test file", lambda: subprocess.run([sys.executable, f"tests/test_{n}.py"], env={**os.environ, "PYTHONPATH": "."}).returncode == 0 and n in open(f"tests/test_{n}.py").read())
t("Python 3.8 syntax", lambda: ast.parse(src, feature_version=(3, 8)) and not any(isinstance(x, ast.BinOp) and isinstance(x.op, ast.BitOr) for f in fns.values() for a in [*f.args.args, *f.args.kwonlyargs, f] for x in ast.walk(getattr(a, "annotation", None) or getattr(a, "returns", None) or ast.Pass())))
print(f"score {sum(score)}/{len(score)}"); sys.exit(0 if all(score) else 1)
