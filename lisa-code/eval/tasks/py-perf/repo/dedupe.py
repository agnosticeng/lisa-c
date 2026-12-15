def find_duplicates(records):
    """Records (dicts with "email" and "name") whose email, compared case-insensitively and without
    surrounding spaces, appeared earlier in the list. Returned in input order."""
    dups = []
    for i, r in enumerate(records):
        key = r["email"].strip().lower()
        for earlier in records[:i]:
            if earlier["email"].strip().lower() == key:
                dups.append(r)
                break
    return dups


def merge_names(records):
    """For each normalized email, the list of distinct names in order of first appearance."""
    out = {}
    for r in records:
        key = r["email"].strip().lower()
        names = out.setdefault(key, [])
        if r["name"] not in names:
            names.append(r["name"])
    return out
