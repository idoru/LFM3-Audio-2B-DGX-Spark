// This child deliberately exits without running cleanup at two different commit boundaries.
import { writeSync } from "node:fs";
import { Session } from "../agent/session.ts";
import type { Backend } from "../agent/provider.ts";

const [, , file, phase] = process.argv;
if (!file) throw new Error("Missing SQLite file");

function crash(): never {
  writeSync(1, "committed");
  process.exit(0);
}

const backend: Backend = {
  reset: () => Promise.resolve({}),
  close() {
    throw new Error("Unexpected shutdown");
  },
  send() {
    throw new Error("Unexpected audio");
  },
  finishSpeech() {
    throw new Error("Unexpected microphone");
  },
  generate(req) {
    if (req.results) crash();
    return Promise.resolve({
      reason: "stop",
      text: "",
      tool_calls: [{ name: "add_todo", arguments: { item: "one" } }],
      context_tokens: 120,
    });
  },
};
const session = await Session.open(file, backend, (message) => {
  if (phase === "effect" && !Buffer.isBuffer(message) && message.type === "controls") crash();
});
await session.handle({ type: "text", text: "add one" });
await session.idle();
throw new Error("Expected the process to stop in the tool round");
