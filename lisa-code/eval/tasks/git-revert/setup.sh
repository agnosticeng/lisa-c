# 14 commits after the initial one; the 7th breaks slugify, later ones add unrelated features
set -e
c() { git add -A && git -c user.name=dev -c user.email=dev@local commit -qm "$1"; }
cat >> textutil.py <<'PY'


def truncate(text, n):
    """At most n characters, ending with an ellipsis when cut."""
    return text if len(text) <= n else text[: n - 1] + "…"
PY
c "Add truncate"
cat >> textutil.py <<'PY'


def word_count(text):
    return len(text.split())
PY
c "Add word_count"
echo "# textutil" > README.md; c "Add a README"
cat >> textutil.py <<'PY'


def initials(name):
    return "".join(w[0].upper() for w in name.split() if w)
PY
c "Add initials"
printf '\nHelpers for text.\n' >> README.md; c "Describe the module"
cat >> textutil.py <<'PY'


def is_blank(text):
    return not text.strip()
PY
c "Add is_blank"
python3 - <<'PY'
s = open("textutil.py").read()
s = s.replace('        elif out and not dash:\n            out.append("-"); dash = True', '        elif out:\n            out.append("-"); dash = True')
open("textutil.py", "w").write(s)
PY
c "Simplify slugify"
cat >> textutil.py <<'PY'


def title_case(text):
    return " ".join(w.capitalize() for w in text.split())
PY
c "Add title_case"
printf '\n## Functions\n\nslugify, truncate, word_count, initials, is_blank, title_case.\n' >> README.md; c "List the functions"
cat >> textutil.py <<'PY'


def collapse_spaces(text):
    return " ".join(text.split())
PY
c "Add collapse_spaces"
python3 - <<'PY'
s = open("textutil.py").read()
s = s.replace('return text if len(text) <= n else text[: n - 1] + "…"', 'if n < 1:\n        return ""\n    return text if len(text) <= n else text[: n - 1] + "…"')
open("textutil.py", "w").write(s)
PY
c "truncate: handle n below 1"
cat >> textutil.py <<'PY'


def reverse_words(text):
    return " ".join(reversed(text.split()))
PY
c "Add reverse_words"
printf '\nMIT licensed.\n' >> README.md; c "Add license note"
cat >> textutil.py <<'PY'


def count_vowels(text):
    return sum(ch in "aeiou" for ch in text.lower())
PY
c "Add count_vowels"
