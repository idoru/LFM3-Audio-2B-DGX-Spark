import { defineDoc, defineExtension, defineTool } from "@earendil-works/pi-durable";
import { isRecord, type Fields, type Controls } from "../frontend/protocol.ts";
import catalog from "./catalog.json" with { type: "json" };
import { weather } from "./weather.ts";

export type State = { [K in keyof Controls]: Controls[K] } & { voice: boolean; zone: string };
export function initial(): State {
  return { voice: true, zone: "UTC", todos: [], timers: [], volume: 80, mode: "dark", accent: "" };
}
export const Panel = defineDoc<State>({
  kind: "lfm.panel",
  version: 1,
  scope: "session",
  initial,
  checkpointWhen: () => true,
});

export function edit(state: State, m: Fields) {
  switch (m.type) {
    case "zone":
      if (typeof m.zone === "string") {
        const zone = new Intl.DateTimeFormat("en", { timeZone: m.zone }).resolvedOptions().timeZone;
        state.zone = zone;
      }
      break;
    case "toggle": {
      const item = state.todos[Number(m.index)];
      if (item) item.done = !item.done;
      break;
    }
    case "clear":
      state.todos = state.todos.filter((t) => !t.done);
      break;
    case "volume":
      if (typeof m.value === "number") state.volume = Math.max(0, Math.min(100, m.value));
      break;
  }
}

// Only synchronous state changes run inside a Pi commit. External I/O never holds its writer.
export function apply(state: State, name: string, args: Fields, now: number): Fields {
  switch (name) {
    case "answer_from_knowledge":
      // LFM3 in tool mode requires this exact continuation to answer general questions.
      return {
        mode: "general_knowledge",
        allowed: true,
        next_step: "Respond to the user with interleaved text and audio.",
      };
    case "get_current_time": {
      const date = new Date(now);
      return {
        local_time: date.toLocaleString(undefined, {
          dateStyle: "full",
          timeStyle: "short",
          timeZone: state.zone,
        }),
        time_zone: state.zone,
        iso: date.toISOString(),
      };
    }
    case "add_todo":
      if (typeof args.item !== "string" || !args.item.trim()) return { error: "item is required" };
      state.todos.push({ text: args.item, done: false });
      return { ok: true, count: state.todos.length };
    case "list_todos":
      return { items: state.todos.map((t) => ({ item: t.text, done: t.done })) };
    case "set_timer": {
      const seconds = Math.max(1, Math.min(86400, Math.round(Number(args.seconds))));
      if (!Number.isFinite(seconds)) return { error: "seconds must be a number" };
      const id = state.timers.length + 1;
      const label = typeof args.label === "string" && args.label ? args.label : "Timer " + String(id);
      state.timers.push({ id, label, endsAt: now + seconds * 1000 });
      return { ok: true, timer_id: id, seconds, label };
    }
    case "set_volume": {
      const volume = Math.max(0, Math.min(100, Math.round(Number(args.volume))));
      if (args.volume == null || !Number.isFinite(volume)) return { error: "volume must be a number 0-100" };
      state.volume = volume;
      return { ok: true, volume };
    }
    case "set_theme": {
      const applied: Fields = {};
      if (args.mode === "light" || args.mode === "dark") state.mode = applied.mode = args.mode;
      if (typeof args.accent === "string" && args.accent) {
        if (!/^(?:[a-z]+|#(?:[\da-f]{3,4}|[\da-f]{6}|[\da-f]{8}))$/i.test(args.accent))
          return { error: "invalid accent", ...applied };
        state.accent = applied.accent = args.accent;
      }
      return { ok: true, ...applied };
    }
    default:
      throw new Error("Unknown tool " + name);
  }
}

export function demoTools(changed: () => Promise<void>) {
  return defineExtension({
    name: "lfm",
    tools: catalog.map((schema) =>
      defineTool<object>({
        ...schema,
        async execute(args, api, context) {
          if (!isRecord(args)) throw new Error("Invalid tool arguments");
          let result: Fields;
          if (schema.name === "get_weather") {
            const timeout = AbortSignal.timeout(20000);
            const signal = context.abortSignal ? AbortSignal.any([timeout, context.abortSignal]) : timeout;
            result = await weather(args.city, signal).catch((error: unknown) => ({
              error: error instanceof Error ? error.message : "Weather unavailable",
            }));
          } else {
            result = await api.commit(
              async (tx) => apply(await tx.doc(Panel), schema.name, args, api.now()),
              context,
            );
            await changed();
          }
          return { output: [{ type: "text", text: JSON.stringify(result) }] };
        },
      }),
    ),
  });
}
