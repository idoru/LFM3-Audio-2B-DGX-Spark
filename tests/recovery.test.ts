import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { Session } from "../agent/session.ts";
import type { Backend, Generation, Segment } from "../agent/provider.ts";
import type { Fields } from "../frontend/protocol.ts";

function result(text: string, tool_calls: Generation["tool_calls"] = []): Generation {
  return { text, tool_calls, reason: "stop", context_tokens: 200 };
}
function fixture(t: TestContext) {
  const dir = mkdtempSync(join(tmpdir(), "lfm-pi-"));
  const file = join(dir, "test.sqlite");
  const inputs: Fields[] = [];
  const caches: Segment[][] = [];
  const events: Fields[] = [];
  const sent: (Fields | Buffer)[] = [];
  const answers: Generation[] = [];
  const backend: Backend = {
    reset(voice, history) {
      caches.push(history);
      return Promise.resolve({ type: "ready", voice, context_tokens: 128, max_context: 30000 });
    },
    finishSpeech: () =>
      Promise.resolve({ type: "asr", full: "Add tea", text: "tea", final: true, finalize_ms: 7 }),
    send(data) {
      sent.push(data);
    },
    generate(input, delta) {
      inputs.push(input);
      const answer = answers.shift();
      if (!answer) throw new Error("Unexpected generation");
      if (answer.text) delta(answer.text);
      return Promise.resolve(answer);
    },
    close() {
      /* The stub has no external resources. */
    },
  };
  let active: Session | undefined;
  const open = async (path = file) => {
    await active?.close();
    active = await Session.open(path, backend, (m) => {
      if (!Buffer.isBuffer(m)) events.push(m);
    });
    return active;
  };
  t.after(async () => {
    await active?.close();
    rmSync(dir, { recursive: true, force: true });
  });
  return { open, file, backend, caches, inputs, events, answers, sent };
}
await test("native audio is prefilled once, reload reuses the cache, cold start replays only committed messages", async (t) => {
  const f = fixture(t);
  const session = await f.open();
  const pcm = Buffer.from([1, 2, 3, 4]);
  f.answers.push(result("", [{ name: "add_todo", arguments: { item: "tea" } }]), result("Added tea."));
  await session.handle({ type: "speech_start" });
  await session.handle(pcm);
  await session.handle({ type: "speech_end" });
  await session.idle();
  assert.deepEqual(f.sent, [{ type: "speech_start" }, pcm]);
  assert.deepEqual(f.inputs, [{ turn: 1 }, { turn: 1, results: [{ ok: true, count: 1 }] }]);
  const expected = await session.history();
  assert.deepEqual(
    expected.history.map((m) => m.role),
    ["user", "assistant", "tool", "assistant"],
  );
  assert.equal(expected.history[0]?.text, "Add tea");
  assert.match(expected.history[1]?.text ?? "", /<function=add_todo>/);
  assert.equal(expected.history[2]?.text, '{"ok":true,"count":1}');
  assert.equal(expected.history.at(-1)?.text, "Added tea.");
  for (let i = 0; i < 3; i++) {
    f.events.length = 0;
    await session.attach();
    assert.deepEqual(
      f.events.map((m) => m.type),
      ["ready", "history", "controls"],
    );
    assert.deepEqual(f.events[1]?.items, expected.items);
  }
  assert.equal(f.caches.length, 1);
  for (let i = 0; i < 3; i++) {
    const restored = await f.open();
    assert.deepEqual(await restored.history(), expected);
    assert.deepEqual(f.caches.at(-1), expected.history);
    assert.deepEqual((await restored.state()).todos, [{ text: "tea", done: false }]);
  }
  assert.equal(f.inputs.length, 2);
  assert.equal(f.answers.length, 0);
});
await test("ordered multi-tool results, deadlines, manual edits and voice mode persist independently of context reset", async (t) => {
  const f = fixture(t);
  const session = await f.open();
  f.answers.push(
    result("", [
      { name: "add_todo", arguments: { item: "coffee" } },
      { name: "list_todos", arguments: {} },
      { name: "set_timer", arguments: { seconds: 60, label: "Tea" } },
      { name: "set_theme", arguments: { mode: "light", accent: "teal" } },
      { name: "set_volume", arguments: { volume: 54 } },
    ]),
    result("Done"),
  );
  await session.handle({ type: "text", text: "Run tools" });
  await session.idle();
  assert.deepEqual(f.inputs[1]?.results, [
    { ok: true, count: 1 },
    { items: [{ item: "coffee", done: false }] },
    { ok: true, timer_id: 1, label: "Tea", seconds: 60 },
    { ok: true, mode: "light", accent: "teal" },
    { ok: true, volume: 54 },
  ]);
  const state = await session.state();
  assert.equal(state.timers.length, 1);
  await session.handle({ type: "toggle", index: 0 });
  await session.handle({ type: "volume", value: 42 });
  await session.handle({ type: "reset", voice: false });
  const next = await f.open();
  assert.deepEqual((await next.history()).history, []);
  assert.deepEqual(await next.state(), {
    ...state,
    voice: false,
    volume: 42,
    todos: [{ text: "coffee", done: true }],
  });
  await next.handle({ type: "clear" });
  const other = await f.open(f.file + ".other");
  assert.equal((await other.state()).timers.length, 0);
  assert.equal((await other.state()).voice, true);
  const again = await f.open();
  assert.deepEqual((await again.state()).todos, []);
  assert.deepEqual((await again.state()).timers, state.timers);
});
await test("lost and cancelled utterances roll back prefill without submitting ASR", async (t) => {
  const f = fixture(t);
  const s = await f.open();
  f.answers.push(result("Hello"));
  await s.handle({ type: "text", text: "Hi" });
  await s.idle();
  const { history } = await s.history();
  for (const action of ["cancel", "disconnect"]) {
    await s.handle({ type: "speech_start" });
    await s.handle(Buffer.alloc(20));
    if (action === "cancel") await s.handle({ type: "speech_cancel" });
    else await s.attach();
    await s.handle({ type: "speech_end" });
    assert.deepEqual(f.caches.at(-1), history);
  }
  assert.equal(f.caches.length, 3);
  assert.equal(f.inputs.length, 1);
  assert.deepEqual((await (await f.open()).history()).history, history);
});
await test(
  "barge-in aborts inference, reconciles the cache and isolates the next turn",
  { timeout: 5000 },
  async (t) => {
    const f = fixture(t);
    const started = Promise.withResolvers<AbortSignal>();
    const generate = f.backend.generate.bind(f.backend);
    f.backend.generate = (_request, delta, signal) =>
      new Promise((resolve) => {
        assert.ok(signal);
        started.resolve(signal);
        delta("partial");
        signal.addEventListener("abort", () => {
          resolve({ ...result("partial"), reason: "interrupted" });
        });
      });
    const session = await f.open();
    await session.handle({ type: "text", text: "Tell a story." });
    const signal = await started.promise;
    await session.handle({ type: "speech_start" });
    assert.equal(signal.aborted, true);
    assert.equal(f.events.find((m) => m.type === "turn_end")?.reason, "interrupted");
    assert.equal(f.caches.length, 2);
    assert.deepEqual(f.caches.at(-1), []);
    assert.equal((await session.history()).items[0]?.text, "Tell a story.");
    f.backend.generate = generate;
    f.answers.push(result("Next answer"));
    await session.handle({ type: "speech_end" });
    await session.idle();
    assert.equal((await session.history()).items.at(-1)?.text, "Next answer");
    assert.equal(f.events.at(-1)?.turn, 2);
  },
);
for (const phase of ["effect", "result"]) {
  await test(
    "crash after tool " + phase + " commit cannot duplicate the effect or resume stale speech",
    async (t) => {
      const f = fixture(t);
      const child = execFileSync(process.execPath, ["tests/crash-worker.ts", f.file, phase], {
        timeout: 10000,
      });
      assert.equal(child.toString(), "committed");
      const session = await f.open();
      await session.attach();
      assert.equal(f.inputs.length, 0);
      assert.deepEqual((await session.state()).todos, [{ text: "one", done: false }]);
      if (phase === "result")
        assert.equal((await session.history()).history.filter((m) => m.role === "tool").length, 1);
      f.answers.push(result("Still here"));
      await session.handle({ type: "text", text: "Are you there?" });
      await session.idle();
      assert.equal((await session.history()).items.at(-1)?.text, "Still here");
      assert.equal((await (await f.open()).state()).todos.length, 1);
    },
  );
}

await test(
  "a reload during tool execution waits for one completed transcript",
  { timeout: 5000 },
  async (t) => {
    const f = fixture(t);
    const started = Promise.withResolvers<boolean>();
    const finish = Promise.withResolvers<Generation>();
    const generate = f.backend.generate.bind(f.backend);
    f.answers.push(result("", [{ name: "set_timer", arguments: { seconds: 5 } }]));
    f.backend.generate = (req, delta, signal) => {
      if (!req.results) return generate(req, delta, signal);
      started.resolve(true);
      return finish.promise;
    };
    const s = await f.open();
    await s.handle({ type: "text", text: "timer" });
    await started.promise;
    const attach = s.attach();
    finish.resolve(result("Timer set"));
    await attach;
    assert.equal(f.events.filter((e) => e.type === "turn_end").length, 1);
    assert.deepEqual(f.events.at(-2)?.items, (await s.history()).items);
    assert.equal(f.caches.length, 1);
    assert.equal((await s.state()).timers.length, 1);
  },
);
