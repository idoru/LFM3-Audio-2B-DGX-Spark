import assert from "node:assert/strict";
import { test } from "node:test";
import { apply, initial, edit } from "../agent/tools.ts";
import { weather } from "../agent/weather.ts";
import catalog from "../agent/catalog.json" with { type: "json" };
import wire from "./protocol.json" with { type: "json" };

await test("Pi and the inference prompt use the demo's exact tool catalog", () => {
  assert.deepEqual(
    catalog.map((t) => t.name),
    wire.ready.tools,
  );
  for (const key of ["constructor", "toString", "__proto__", "missing"])
    assert.throws(() => apply(initial(), key, {}, 0));
  assert.deepEqual(apply(initial(), "answer_from_knowledge", {}, 0), {
    mode: "general_knowledge",
    allowed: true,
    next_step: "Respond to the user with interleaved text and audio.",
  });
});
await test("timer deadlines and volume stay in range, including numeric strings", () => {
  const s = initial();
  apply(s, "set_timer", { seconds: -1 }, 10);
  apply(s, "set_timer", { seconds: "90000", label: "Tea" }, 10);
  assert.deepEqual(s.timers, [
    { id: 1, label: "Timer 1", endsAt: 1010 },
    { id: 2, label: "Tea", endsAt: 86400010 },
  ]);
  const values = [-10, "54.6", 110, null, "abc"].map(
    (volume) => apply(s, "set_volume", { volume }, 0).volume,
  );
  assert.deepEqual(values, [0, 55, 100, undefined, undefined]);
  assert.ok(apply(s, "set_timer", {}, 0).error);
  assert.equal(s.timers.length, 2);
});
await test("timezone comes from the client and bad todos are rejected", () => {
  const s = initial();
  edit(s, { type: "zone", zone: "Asia/Tokyo" });
  assert.equal(apply(s, "get_current_time", {}, 0).time_zone, "Asia/Tokyo");
  assert.ok(apply(s, "add_todo", { item: " " }, 0).error);
  assert.equal(s.todos.length, 0);
});
await test("weather success and failures without external requests", async (t) => {
  const responses = [
    Response.json({ results: [{ name: "New York", latitude: 40, longitude: -74 }] }),
    Response.json({ current: { weather_code: 61, temperature_2m: 16 } }),
    new Response(null, { status: 503 }),
  ];
  const urls: string[] = [];
  t.mock.method(globalThis, "fetch", (url: string) => {
    urls.push(url);
    return Promise.resolve(responses.shift());
  });
  const signal = new AbortController().signal;
  const result = await weather("New York", signal);
  assert.equal(result.condition, "light rain");
  assert.equal(result.temperature_c, 16);
  assert.ok(urls[0]?.includes("New%20York"));
  assert.ok(urls[1]?.includes("longitude=-74"));
  await assert.rejects(weather("Paris", signal), /unavailable/);
});
