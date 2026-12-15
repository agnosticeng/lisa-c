import { test } from "node:test";
import assert from "node:assert/strict";
import { totals, topSpender } from "../src/report.js";
test("usd", async () => assert.deepEqual(await totals(["alice", "carol"], "USD"), { alice: 46.75, carol: 0 }));
test("gbp", async () => assert.deepEqual(await totals(["bob"], "GBP"), { bob: 84.15 }));
test("empty", async () => assert.equal(await topSpender([]), null));
test("unknown currency", async () => await assert.rejects(totals(["alice"], "XYZ"), /XYZ/));
test("unknown user", async () => await assert.rejects(totals(["alice", "dave"]), /dave/));
test("concurrent", async () => {
  const t = Date.now(); await totals(Array(20).fill("alice")); assert.ok(Date.now() - t < 150, "took " + (Date.now() - t));
});
