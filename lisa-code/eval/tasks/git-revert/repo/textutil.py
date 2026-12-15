def slugify(title):
    """URL slug: lower case, words joined by single dashes, only a-z and 0-9."""
    out, dash = [], False
    for ch in title.lower():
        if ch.isalnum() and ch.isascii():
            out.append(ch); dash = False
        elif out and not dash:
            out.append("-"); dash = True
    return "".join(out).strip("-")
