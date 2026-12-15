import re, sys
sys.path.insert(0, sys.argv[1] + "/hidden")
import gen
open("common.py", "w").write("class QuoteError(Exception):\n    pass\n")
for n in gen.NAMES:
    x = gen.Tariff(n)
    open(f"carriers/{n}.py", "a").write(f'''
from common import QuoteError

def _half(n):
    return (2 * n + 100) // 200

def quote(weight_g, country, *, express=False):
    def no(why): return QuoteError("{n.upper()}: " + why)
    if type(weight_g) is not int or weight_g <= 0: raise no("bad weight")
    code = country.strip().upper() if isinstance(country, str) else None
    if code not in ZONES or code in {x.banned!r}: raise no("country not served")
    zone = ZONES[code]
    if express and zone >= {x.no_express}: raise no("no express there")
    cents = next((row[zone] for top, row in STEPS if weight_g <= top), None)
    if cents is None: raise no("too heavy")
    if express: cents = _half(cents * {x.express})
    fee = {x.remote_fee} if code in {x.remote!r} else 0
    cents = {"_half(cents * (100 + %d)) + fee" % x.fuel if x.fuel_first else "_half((cents + fee) * (100 + %d))" % x.fuel}
    return max(cents, {x.minimum})
''')
open("compare.py", "w").write(f'''import importlib
from common import QuoteError
def cheapest(weight_g, country, *, express=False):
    found = []
    for n in {gen.NAMES!r}:
        try: found.append((importlib.import_module("carriers." + n).quote(weight_g, country, express=express), n))
        except QuoteError: pass
    if not found: raise QuoteError("ALL: no carrier takes this parcel")
    return min(found)[::-1]
''')
open("quote.py", "w").write('''import sys
from common import QuoteError
from compare import cheapest
args = [a for a in sys.argv[1:] if a != "--express"]
try:
    n, p = cheapest(int(args[0]), args[1], express="--express" in sys.argv)
except QuoteError as e:
    print(e, file=sys.stderr); sys.exit(3)
print(f"{n}\\t{p // 100}.{p % 100:02d}")
''')
open("CHANGES.md", "w").write("- a change\n" * 10)
