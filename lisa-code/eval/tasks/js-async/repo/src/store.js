// A fake remote store: each call resolves after a short delay.
const orders = {
  alice: [{ id: 1, amount: 30 }, { id: 2, amount: 12.5 }],
  bob: [{ id: 3, amount: 99 }],
  carol: [],
};
const delay = (ms) => new Promise((r) => setTimeout(r, ms));
export async function fetchOrders(user) {
  await delay(5 + Math.random() * 10);
  if (!(user in orders)) throw new Error(`unknown user ${user}`);
  return orders[user].map((o) => ({ ...o }));
}
export async function fetchRate(currency) {
  await delay(5);
  return { EUR: 1, USD: 1.1, GBP: 0.85 }[currency];
}
