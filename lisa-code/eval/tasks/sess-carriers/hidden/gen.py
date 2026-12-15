"""The carriers' tariffs: writes carriers/NAME.py for the task, and gives the reference quotes to the check."""
import random, sys
NAMES = ("alpha", "bravo", "coral", "delta", "ember", "fjord")
CODES = ("AD AE AL AM AR AT AU AZ BA BE BG BH BO BR BY CA CH CL CN CO CR CY CZ DE DK DO DZ EC EE EG ES FI FR GB GE GR GT HK "
         "HN HR HU ID IE IL IN IS IT JM JO JP KE KR KW KZ LB LI LT LU LV MA MC MD ME MK MT MX MY NI NL NO NZ OM PA PE PH PK PL "
         "PT PY QA RO RS RU SA SE SG SI SK SM SV TH TN TR TW UA US UY VA VE VN ZA").split()
class Tariff:
    def __init__(self, name):
        r = random.Random("tariff " + name); self.name = name
        self.zone = {c: r.randint(1, 5) for c in CODES if r.random() < 0.8}
        w, base = 0, r.randint(350, 600); self.steps = []
        for _ in range(170):
            w += r.choice((100, 250, 250, 500)); base += r.randint(15, 90)
            self.steps.append((w, [base + z * r.randint(40, 160) for z in range(5)]))
        self.fuel = r.randint(6, 19)
        self.remote = sorted(r.sample(sorted(self.zone), 9)); self.remote_fee = r.randint(200, 900)
        self.express = r.choice((140, 150, 165, 175)); self.no_express = r.randint(4, 5)
        self.minimum = r.randint(700, 1400); self.banned = sorted(r.sample([c for c in sorted(self.zone) if c not in self.remote], 4))
        self.fuel_first = r.random() < 0.5
    def quote(self, grams, code, express=False):
        """cents, or None when the carrier refuses"""
        if type(grams) is not int or grams <= 0 or grams > self.steps[-1][0] or code not in self.zone or code in self.banned: return None
        z = self.zone[code]
        if express and z >= self.no_express: return None
        cents = next(row[z - 1] for top, row in self.steps if grams <= top)
        half = lambda n: (2 * n + 100) // 200  # n / 100, halves up
        if express: cents = half(cents * self.express)
        fee = self.remote_fee if code in self.remote else 0
        cents = half(cents * (100 + self.fuel)) + fee if self.fuel_first else half((cents + fee) * (100 + self.fuel))
        return max(cents, self.minimum)
    def source(self):
        o = [f'"""Tariff of the carrier {self.name}, as received. All amounts are cents, all weights grams."""', "",
             "# Note 1. The zone of a country is in ZONES; a country that is not there is not served.", "ZONES = {"]
        o += [f'    "{c}": {z},' for c, z in self.zone.items()] + ["}", "",
              f"# Note 2. Countries suspended until further notice, although they have a zone: {', '.join(self.banned)}.", "",
              "# Note 3. A parcel pays the first step whose weight is at least its own. Above the last step it is refused.",
              "STEPS = ["]
        for i, (w, row) in enumerate(self.steps):
            if i == 84: o.append(f"    # Note 4. Express multiplies the price of the step by {self.express} percent, rounded to the cent, halves up.\n"
                                 f"    # Express is refused from zone {self.no_express} on.")
            o.append("    (%d, {%s})," % (w, ", ".join(f"{z + 1}: {p}" for z, p in enumerate(row))))
        o += ["]", "", f"# Note 5. Remote countries: {', '.join(self.remote)}. They pay a fee of {self.remote_fee}.",
              f"# Note 6. Fuel adds {self.fuel} percent, rounded to the cent, halves up. " +
              ("It applies before the remote fee is added." if self.fuel_first else "It applies to the price with the remote fee."),
              f"# Note 7. No parcel costs less than {self.minimum}, everything included."]
        return "\n".join(o) + "\n"
if __name__ == "__main__":
    for n in NAMES: open(f"{sys.argv[1]}/carriers/{n}.py", "w").write(Tariff(n).source())
