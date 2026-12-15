cat > src/report.js <<'JS'
import { fetchOrders, fetchRate } from "./store.js";
export async function totals(users, currency = "EUR") {
  const rate = await fetchRate(currency);
  if (rate === undefined) throw new Error(`unknown currency ${currency}`);
  const all = await Promise.all(users.map((u) => fetchOrders(u)));
  const out = {};
  users.forEach((u, i) => { out[u] = Math.round(all[i].reduce((s, o) => s + o.amount, 0) * rate * 100) / 100; });
  return out;
}
export async function topSpender(users) {
  const t = await totals(users);
  let best = null;
  for (const u of Object.keys(t)) if (best === null || t[u] > t[best]) best = u;
  return best;
}
JS
