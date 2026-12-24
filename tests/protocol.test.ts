import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeReply, encodeFrames, MicFramer } from "../frontend/audio.ts";
import { parseMessage } from "../frontend/protocol.ts";
import wire from "./protocol.json" with { type: "json" };

await test("the browser reads the server's text turn and nullable timing fields", () => {
  for (const event of [wire.ready, wire.turnStart, wire.text, wire.turnEnd]) {
    assert.deepEqual(parseMessage(JSON.stringify(event)), event);
  }
});

await test("incomplete and incorrectly typed server events are rejected", () => {
  for (const event of [
    null,
    [],
    { type: "unknown" },
    { ...wire.ready, voice: "false" },
    { ...wire.text, turn: "1" },
    { ...wire.turnEnd, stats: { ttft_ms: "12" } },
    { type: "tool_call", turn: 1, id: "id", name: "set_timer", arguments: [] },
  ]) {
    assert.throws(() => parseMessage(JSON.stringify(event)), /Invalid server message/);
  }
  assert.throws(() => parseMessage("{"), SyntaxError);
});

await test("microphone batches are clamped and sent little-endian", () => {
  const bytes = encodeFrames([new Float32Array([-2, 0]), new Float32Array([2])]);
  assert.deepEqual([...new Uint8Array(bytes)], wire.microphone);
});

await test("reply packets contain a uint32 turn followed by signed samples", () => {
  const packet = new Uint8Array(wire.reply);
  const { turn, samples } = decodeReply(packet.buffer);
  assert.equal(turn, 1);
  assert.deepEqual([...samples], [-32767 / 32768, 0, 32767 / 32768]);
  packet.set([4, 3, 2, 1]);
  assert.equal(decodeReply(packet.buffer).turn, 0x01020304);
  for (const size of [0, 3, 4, 5, 7])
    assert.throws(() => decodeReply(new ArrayBuffer(size)), /Invalid audio/);
});

for (const rate of [44100, 48000]) {
  await test("resampling at " + String(rate) + " Hz preserves 20 ms frames across worklet callbacks", () => {
    const framer = new MicFramer(rate);
    const frames: Float32Array[] = [];
    framer.push([], () => assert.fail("no input"));
    for (let i = 0; i < rate; i += 128) {
      const size = Math.min(128, rate - i);
      framer.push([new Float32Array(size).fill(0.25), new Float32Array(size).fill(0.75)], (frame) => {
        frames.push(frame);
      });
    }
    assert.equal(frames.length, 50);
    assert.equal(new Set(frames).size, 50);
    for (const frame of frames) {
      assert.equal(frame.length, 320);
      assert.ok(frame.every((sample) => sample === 0.5));
    }
  });
}
