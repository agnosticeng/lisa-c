import re
def _text(t):
    if not isinstance(t, str): raise TypeError("text must be str")
def slugify(text, *, sep="-"):
    _text(text)
    return sep.join(re.findall(r"[a-z0-9]+", text.lower()))
def truncate(text, width, *, ending="..."):
    _text(text)
    if width < len(ending): raise ValueError("width too small")
    return text if len(text) <= width else text[:width - len(ending)] + ending
def wrap_words(text, width, *, indent=""):
    _text(text)
    if width <= len(indent): raise ValueError("width too small")
    out = []
    for w in text.split():
        if out and len(out[-1]) + 1 + len(w) <= width: out[-1] += " " + w
        else: out.append(indent + w)
    return out
def count_words(text, *, ignore_case=False):
    _text(text)
    r = {}
    for w in re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.lower() if ignore_case else text): r[w] = r.get(w, 0) + 1
    return r
def template(text, values, *, missing=None):
    _text(text)
    def sub(m):
        if m[1] in values: return str(values[m[1]])
        if missing is None: raise ValueError("no value for " + m[1])
        return missing
    return re.sub(r"\{(\w+)\}", sub, text)
