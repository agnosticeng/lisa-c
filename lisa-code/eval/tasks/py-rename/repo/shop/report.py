from .pricing import calc_total as total_of


def daily(carts):
    # calc_total is applied per cart, without tax
    return [total_of(c.items) for c in carts]
