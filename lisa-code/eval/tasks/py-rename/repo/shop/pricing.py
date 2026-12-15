def calc_total(items, tax_rate=0.0):
    """Total price of (price, qty) pairs, with tax."""
    subtotal = sum(p * q for p, q in items)
    return round(subtotal * (1 + tax_rate), 2)
