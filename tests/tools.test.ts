import assert from "node:assert/strict";
import { test } from "node:test";
import { createTools, runTool, type Timer, type Todo, type ToolUI } from "../frontend/tools.ts";
import wire from "./protocol.json" with { type: "json" };

function setup(initial = "[]") {
  let stored = initial;
  const storage = {
    getItem: () => stored,
    setItem: (_key: string, value: string) => {
      stored = value;
    },
  };
  const timers: Timer[] = [];
  const volumes: number[] = [];
  let rendered: readonly Todo[] = [];
  const ui: ToolUI = {
    renderTodos(items) {
      rendered = items;
    },
    addTimer(timer) {
      timers.push(timer);
    },
    setVolume(value) {
      volumes.push(value);
    },
    setThemeMode() {
      assert.fail("unexpected theme call");
    },
    setAccent() {
      assert.fail("unexpected color call");
    },
  };
  return {
    ...createTools(ui, storage),
    timers,
    volumes,
    todos: () => rendered,
    reload: () => createTools(ui, storage),
  };
}

await test("tool names match the Python catalog and inherited names never dispatch", async () => {
  const { tools } = setup();
  assert.deepEqual(
    Object.keys(tools).sort(),
    wire.ready.tools.filter((name) => !wire.serverTools.includes(name)).sort(),
  );
  for (const name of ["constructor", "toString", "__proto__", "missing"]) {
    assert.deepEqual(await runTool(tools, name, {}), { error: "unknown tool " + name });
  }
});

await test("timer durations and volume stay in range, including numeric strings", async () => {
  const { tools, timers, volumes } = setup();
  await runTool(tools, "set_timer", { seconds: -1 });
  await runTool(tools, "set_timer", { seconds: "90000", label: "Tea" });
  assert.deepEqual(
    timers.map((t) => [t.id, t.label, t.seconds]),
    [
      [1, "Timer 1", 1],
      [2, "Tea", 86400],
    ],
  );
  for (const volume of [-10, "54.6", 110, null, "abc"]) await runTool(tools, "set_volume", { volume });
  assert.deepEqual(volumes, [0, 55, 100]);
  assert.ok((await runTool(tools, "set_timer", {})).error);
  assert.equal(timers.length, 2);
});

await test("bad storage is ignored and completed todos stay cleared after reload", async () => {
  const session = setup('[null,{"text":5,"done":false}]');
  assert.deepEqual(session.todos(), []);
  await runTool(session.tools, "add_todo", { item: "tea" });
  await runTool(session.tools, "add_todo", { item: "coffee" });
  session.toggleTodo(0);
  session.clearDone();
  assert.deepEqual(await runTool(session.reload().tools, "list_todos", {}), {
    items: [{ item: "coffee", done: false }],
  });
});

await test("weather requests handle success and service failures without real network calls", async (t) => {
  const { tools } = setup();
  const responses = [
    Response.json({ results: [{ name: "New York", country: "US", latitude: 40, longitude: -74 }] }),
    Response.json({ current: { weather_code: 61, temperature_2m: 16 } }),
    new Response(null, { status: 503 }),
  ];
  const urls: string[] = [];
  t.mock.method(globalThis, "fetch", (url: string) => {
    urls.push(url);
    return Promise.resolve(responses.shift());
  });
  const weather = await runTool(tools, "get_weather", { city: "New York" });
  assert.equal(weather.condition, "light rain");
  assert.equal(weather.temperature_c, 16);
  assert.ok(urls[0]?.includes("New%20York"));
  assert.ok(urls[1]?.includes("longitude=-74"));
  assert.deepEqual(await runTool(tools, "get_weather", { city: "Paris" }), {
    error: "Weather service unavailable",
  });
});
