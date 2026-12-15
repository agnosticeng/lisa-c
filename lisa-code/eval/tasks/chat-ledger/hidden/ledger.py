import csv, json, os, re, sys
P = os.environ.get("LEDGER", "ledger.json")
def die(m): sys.stderr.write("error: %s\n" % m); sys.exit(2)
def load():
    try: return json.load(open(P))
    except FileNotFoundError: return {"entries": [], "past": []}
def save(d): json.dump(d, open(P, "w"))
def cents(s):
    m = re.fullmatch(r"(-?)(\d+)(?:\.(\d{1,2}))?", s)
    if not m: die("invalid amount %r" % s)
    v = int(m[2]) * 100 + int((m[3] or "0").ljust(2, "0"))
    return -v if m[1] else v
def show(c): return "%s%d.%02d" % ("-" if c < 0 else "", abs(c) // 100, abs(c) % 100)
def main(a):
    need = {"add": 2, "list": 0, "balance": 0, "remove": 1, "transfer": 3, "import": 1, "undo": 0}
    if not a or a[0] not in need: die("unknown command")
    if len(a) - 1 != need[a[0]]: die("%s needs %d arguments" % (a[0], need[a[0]]))
    d = load(); e = list(d["entries"]); c = a[0]
    new = lambda t, v: e.append({"description": t, "amount_cents": v})
    if c == "list":
        for x in e: print("%s\t%s" % (x["description"], show(x["amount_cents"])))
        return
    if c == "balance": print(show(sum(x["amount_cents"] for x in e))); return
    if c == "undo":
        if not d["past"]: die("nothing to undo")
        d["entries"] = d["past"].pop(); save(d); return
    if c == "add": new(a[1], cents(a[2]))
    if c == "remove":
        if not a[1].isdigit() or not 1 <= int(a[1]) <= len(e): die("no entry %s" % a[1])
        del e[int(a[1]) - 1]
    if c == "transfer": v = cents(a[3]); new("to " + a[2], -v); new("from " + a[1], v)
    if c == "import":
        try: rows = list(csv.DictReader(open(a[1], newline="")))
        except OSError as x: die(str(x))
        for r in rows: new(r["description"], cents(r["amount"]))
    d["past"].append(d["entries"]); d["entries"] = e; save(d)
main(sys.argv[1:])
