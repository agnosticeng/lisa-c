class Inventory:
    def __init__(self):
        self.items = {}

    def add(self, name, qty, price):
        if name in self.items:
            self.items[name]["qty"] = qty
        else:
            self.items[name] = {"qty": qty, "price": price}

    def remove(self, name, qty):
        item = self.items[name]
        item["qty"] -= qty
        if item["qty"] < 0:
            del self.items[name]

    def total_value(self):
        return sum(i["qty"] * i["price"] for i in self.items.values())
