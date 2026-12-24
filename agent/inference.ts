import { once } from "node:events";
import WebSocket from "ws";
import catalog from "./catalog.json" with { type: "json" };
import { isRecord, type Fields } from "../frontend/protocol.ts";
import type { Backend, Generation, Segment } from "./provider.ts";

// One outstanding command per cache. Audio and partial transcripts pass straight through.
export async function connectBackend(
  path: string,
  emit: (message: Fields | Buffer) => void,
  disconnected: () => void,
): Promise<Backend> {
  const socket = new WebSocket("ws+unix:" + path + ":/inference");
  await once(socket, "open");
  let pending:
    | { resolve: (value: Fields) => void; reject: (error: Error) => void; delta?: (text: string) => void }
    | undefined;
  socket.on("close", () => {
    pending?.reject(new Error("Inference disconnected"));
    disconnected();
  });
  socket.on("error", () => {
    socket.terminate();
  });
  socket.on("message", (data, binary) => {
    if (!Buffer.isBuffer(data)) return;
    if (binary) {
      emit(data);
      return;
    }
    const packet: unknown = JSON.parse(data.toString());
    if (!isRecord(packet)) return;
    if (packet.type === "text" && typeof packet.delta === "string") {
      pending?.delta?.(packet.delta);
      return;
    }
    if (packet.type === "asr" && !packet.final) {
      emit(packet);
      return;
    }
    if (packet.type === "error") {
      pending?.reject(new Error(String(packet.message)));
      socket.terminate();
      return;
    }
    pending?.resolve(packet);
    pending = undefined;
  });
  function send(message: Fields | Buffer) {
    if (socket.readyState !== WebSocket.OPEN) throw new Error("Inference unavailable");
    socket.send(Buffer.isBuffer(message) ? message : JSON.stringify(message));
  }
  function request(message: Fields, delta?: (text: string) => void) {
    return new Promise<Fields>((resolve, reject) => {
      if (pending) throw new Error("Concurrent inference request");
      pending = { resolve, reject, ...(delta ? { delta } : {}) };
      send(message);
    });
  }
  return {
    send,
    close: () => {
      socket.close();
    },
    reset: (voice: boolean, history: Segment[]) => request({ type: "reset", voice, history, tools: catalog }),
    finishSpeech: () => request({ type: "speech_end" }),
    async generate(command, delta, signal) {
      signal?.throwIfAborted();
      const stop = () => {
        if (socket.readyState === WebSocket.OPEN) send({ type: "interrupt" });
      };
      signal?.addEventListener("abort", stop, { once: true });
      try {
        const response = await request({ type: "generate", ...command }, delta);
        if (!generated(response)) throw new Error("Bad inference response");
        return response;
      } finally {
        signal?.removeEventListener("abort", stop);
      }
    },
  };
}

function generated(value: Fields): value is Fields & Generation {
  return (
    value.type === "generated" &&
    typeof value.reason === "string" &&
    typeof value.text === "string" &&
    typeof value.context_tokens === "number" &&
    Array.isArray(value.tool_calls) &&
    value.tool_calls.every(
      (call: unknown) => isRecord(call) && typeof call.name === "string" && isRecord(call.arguments),
    )
  );
}
