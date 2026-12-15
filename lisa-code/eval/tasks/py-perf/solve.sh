cat > dedupe.py <<'PY'
def find_duplicates(records):
    seen, dups = set(), []
    for r in records:
        k = r["email"].strip().lower()
        if k in seen: dups.append(r)
        else: seen.add(k)
    return dups

def merge_names(records):
    out, seen = {}, set()
    for r in records:
        k = r["email"].strip().lower()
        if (k, r["name"]) in seen: continue
        seen.add((k, r["name"])); out.setdefault(k, []).append(r["name"])
    return out
PY
