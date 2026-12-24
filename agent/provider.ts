import {
  createAssistantMessageEventStream,
  createModels,
  createProvider,
  type AssistantMessage,
  type Message,
  type StreamFunction,
  type ToolCall,
} from "@earendil-works/pi-ai";
import type { Fields, HistoryItem } from "../frontend/protocol.ts";

export interface Segment {
  role: "user" | "assistant" | "tool";
  text: string;
}
export interface Generation {
  text: string;
  tool_calls: Pick<ToolCall, "name" | "arguments">[];
  reason: string;
  context_tokens: number;
}
export interface Backend {
  send(packet: Fields | Buffer): void;
  reset(voice: boolean, history: Segment[]): Promise<Fields>;
  finishSpeech(): Promise<Fields>;
  generate(
    request: Fields,
    onText: (delta: string) => void,
    signal: AbortSignal | undefined,
  ): Promise<Generation>;
  close(): void;
}

function content(m: Message) {
  return typeof m.content === "string"
    ? m.content
    : m.content.map((c) => (c.type === "text" ? c.text : "")).join("");
}
function markup(call: ToolCall) {
  const params = Object.entries(call.arguments)
    .map(
      ([name, value]) =>
        "<parameter=" +
        name +
        ">" +
        (typeof value === "string" ? value : JSON.stringify(value)) +
        "</parameter>",
    )
    .join("");
  return "<tool_call><function=" + call.name + ">" + params + "</function></tool_call>";
}

// Only the active Pi context is replayed. Never dispatch historical tool calls or play old PCM.
export function replay(messages: readonly Message[]) {
  const history: Segment[] = [];
  const items: HistoryItem[] = [];
  // A submitted question can outlive its aborted answer. Retain it in the visible
  // transcript, but never prompt LFM to finish an abandoned request on the next turn.
  // Keep real tool effects even if the process died before their spoken confirmation.
  let pendingStart: number | undefined;
  function discardUnanswered() {
    if (pendingStart !== undefined) history.length = pendingStart;
  }
  for (const m of messages) {
    const text = content(m);
    switch (m.role) {
      case "system":
        break; // new_session supplies LFM's chat template and tool definitions.
      case "user":
        discardUnanswered();
        pendingStart = history.length;
        history.push({ role: "user", text });
        items.push({ role: "user", text });
        break;
      case "assistant": {
        const calls = m.content.filter((c) => c.type === "toolCall");
        if (!calls.length) pendingStart = undefined;
        history.push({ role: "assistant", text: text + calls.map(markup).join("") });
        if (text) items.push({ role: "assistant", text });
        break;
      }
      case "toolResult": {
        if (m.toolName !== "answer_from_knowledge") pendingStart = undefined;
        const prev = history.at(-1);
        if (prev?.role === "tool") prev.text += "\n" + text;
        else history.push({ role: "tool", text });
        items.push({
          role: "tool",
          text:
            m.toolName === "answer_from_knowledge" ? "🧠 " + m.toolName : "⚙ " + m.toolName + " → " + text,
        });
        break;
      }
    }
  }
  discardUnanswered();
  return { history, items };
}

function input(messages: Message[], audio: boolean, emit: (message: Fields) => void) {
  const last = messages.at(-1);
  if (last?.role === "user") return audio ? {} : { text: content(last) };
  if (last?.role !== "toolResult") throw new Error("Unexpected LFM continuation");
  const results: unknown[] = [];
  for (const m of messages.slice().reverse()) {
    if (m.role !== "toolResult") break;
    const raw = content(m);
    emit({ type: "tool_result", id: m.toolCallId, text: raw });
    try {
      results.unshift(JSON.parse(raw));
    } catch {
      results.unshift({ error: raw });
    }
  }
  return { results };
}

export interface Turn {
  id: number;
  audio: boolean;
  answer: string;
  stats: Fields;
  reason: string;
}

export function modelsFor(backend: Backend, current: () => Turn, emit: (message: Fields) => void) {
  const models = createModels();
  const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
  const stream: StreamFunction = (model, request, options) => {
    const events = createAssistantMessageEventStream();
    const message: AssistantMessage = {
      role: "assistant",
      api: model.api,
      provider: model.provider,
      model: model.id,
      timestamp: Date.now(),
      stopReason: "pending",
      content: [],
      usage: { ...cost, totalTokens: 0, cost: { ...cost, total: 0 } },
    };
    const run = async () => {
      const turn = current();
      const command = { turn: turn.id, ...input(request.messages, turn.audio, emit) };
      events.push({ type: "start", partial: message });
      let text = "";
      const result = await backend.generate(
        command,
        (delta) => {
          if (!text) {
            message.content.push({ type: "text", text: "" });
            events.push({ type: "text_start", contentIndex: 0, partial: message });
          }
          text += delta;
          message.content[0] = { type: "text", text };
          events.push({ type: "text_delta", contentIndex: 0, delta, partial: message });
          emit({ type: "text", turn: turn.id, delta });
        },
        options?.signal,
      );
      const { text: answer, tool_calls: calls, ...stats } = result;
      turn.stats = { ...turn.stats, ...stats };
      turn.reason = result.reason;
      turn.answer = answer;
      if (options?.signal?.aborted || result.reason === "interrupted") throw new Error("Interrupted");
      if (text) events.push({ type: "text_end", contentIndex: 0, content: text, partial: message });
      message.content = answer ? [{ type: "text", text: answer }] : [];
      for (const call of calls) {
        const toolCall: ToolCall = { ...call, id: crypto.randomUUID(), type: "toolCall" };
        const contentIndex = message.content.push(toolCall) - 1;
        events.push({ type: "toolcall_start", contentIndex, partial: message });
        events.push({
          type: "toolcall_delta",
          contentIndex,
          delta: JSON.stringify(call.arguments),
          partial: message,
        });
        events.push({ type: "toolcall_end", contentIndex, toolCall, partial: message });
        emit({ type: "tool_call", turn: turn.id, server: true, ...call, id: toolCall.id });
      }
      if (calls.length) emit({ type: "tool_round", turn: turn.id, stats });
      message.stopReason = calls.length ? "toolUse" : result.reason === "length" ? "length" : "stop";
      events.push({ type: "done", reason: message.stopReason, message });
      events.end(message);
    };
    run().catch((error: unknown) => {
      message.stopReason = options?.signal?.aborted ? "aborted" : "error";
      message.errorMessage = error instanceof Error ? error.message : "Inference failed";
      events.push({ type: "error", reason: message.stopReason, error: message });
      events.end(message);
    });
    return events;
  };
  models.setProvider(
    createProvider({
      id: "lfm",
      name: "LFM3",
      auth: { apiKey: { name: "local", resolve: () => Promise.resolve({ auth: {} }) } },
      models: [
        {
          id: "audio",
          name: "LFM3 Audio",
          provider: "lfm",
          api: "lfm",
          baseUrl: "local",
          input: ["text"],
          reasoning: false,
          contextWindow: 32768,
          maxTokens: 1500,
          cost,
        },
      ],
      api: { stream, streamSimple: stream },
    }),
  );
  return models;
}
