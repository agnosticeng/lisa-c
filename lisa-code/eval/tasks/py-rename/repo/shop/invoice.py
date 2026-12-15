from . import pricing


def invoice_lines(items, tax_rate):
    lines = ["%s x %d" % (p, q) for p, q in items]
    lines.append("total: %.2f" % pricing.calc_total(items, tax_rate))
    return lines
