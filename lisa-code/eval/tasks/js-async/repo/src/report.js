import { fetchOrders, fetchRate } from "./store.js";

// Total spent by each user, converted to the currency, rounded to cents.
export async function totals(users, currency = "EUR") {
  const rate = fetchRate(currency);
  const out = {};
  users.forEach(async (u) => {
    const orders = await fetchOrders(u);
    out[u] = Math.round(orders.reduce((s, o) => s + o.amount, 0) * rate * 100) / 100;
  });
  return out;
}

// The user who spent the most, or null when there are no users.
export async function topSpender(users) {
  const t = totals(users);
  let best = null;
  for (const u of Object.keys(t)) if (best === null || t[u] > t[best]) best = u;
  return best;
}
