// Browser counterpart to server/app.py. Only validated data leaves the wire boundary.
export type Fields = Record<string, unknown>;
export type ClientMessage =
  | { type: "speech_start" | "speech_end" | "speech_cancel" | "interrupt" }
  | { type: "text"; text: string }
  | { type: "reset"; voice: boolean }
  | { type: "tool_result"; id: string; result: Fields };

export interface Stats {
  finalize_ms?: number | null;
  ttft_ms?: number | null;
  ttfa_ms?: number | null;
  audio_s?: number | null;
  rtf?: number | null;
  context_tokens?: number | null;
}

export type ServerMessage =
  | { type: "ready"; voice: boolean; context_tokens: number; max_context: number }
  | { type: "asr"; text: string; final: boolean; cancelled?: boolean; full?: string; audio_s?: number }
  | { type: "turn_start" | "tool_round"; turn: number }
  | { type: "text"; turn: number; delta: string }
  | { type: "tool_call"; turn: number; id: string; name: string; arguments: Fields; server?: boolean }
  | { type: "turn_end"; turn: number; reason: string; text: string; stats: Stats }
  | { type: "notice" | "error"; message: string };

export function isRecord(value: unknown): value is Fields {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function validStats(value: unknown): value is Stats {
  return (
    isRecord(value) &&
    ["finalize_ms", "ttft_ms", "ttfa_ms", "audio_s", "rtf", "context_tokens"].every(
      (key) => value[key] == null || Number.isFinite(value[key]),
    )
  );
}

function isMessage(m: unknown): m is ServerMessage {
  if (!isRecord(m)) return false;
  const turn = Number.isSafeInteger(m.turn);
  switch (m.type) {
    case "ready":
      return (
        typeof m.voice === "boolean" &&
        Number.isFinite(m.context_tokens) &&
        typeof m.max_context === "number" &&
        m.max_context > 0
      );
    case "asr":
      return (
        typeof m.text === "string" &&
        typeof m.final === "boolean" &&
        (m.cancelled === undefined || typeof m.cancelled === "boolean") &&
        (m.full === undefined || typeof m.full === "string") &&
        (m.audio_s === undefined || Number.isFinite(m.audio_s))
      );
    case "turn_start":
    case "tool_round":
      return turn;
    case "text":
      return turn && typeof m.delta === "string";
    case "tool_call":
      return (
        turn &&
        typeof m.id === "string" &&
        typeof m.name === "string" &&
        isRecord(m.arguments) &&
        (m.server === undefined || typeof m.server === "boolean")
      );
    case "turn_end":
      return turn && typeof m.reason === "string" && typeof m.text === "string" && validStats(m.stats);
    case "error":
    case "notice":
      return typeof m.message === "string";
    default:
      return false;
  }
}

export function parseMessage(raw: string): ServerMessage {
  const message: unknown = JSON.parse(raw);
  if (!isMessage(message)) throw new Error("Invalid server message");
  return message;
}
