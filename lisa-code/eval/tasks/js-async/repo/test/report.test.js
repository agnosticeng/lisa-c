import { test } from "node:test";
import assert from "node:assert/strict";
import { totals, topSpender } from "../src/report.js";

test("totals in EUR", async () => {
  assert.deepEqual(await totals(["alice", "bob"]), { alice: 42.5, bob: 99 });
});
test("top spender", async () => {
  assert.equal(await topSpender(["alice", "bob", "carol"]), "bob");
});
