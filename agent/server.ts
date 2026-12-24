import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, readFileSync } from "node:fs";
import { createServer as http, type IncomingMessage, type RequestListener } from "node:http";
import { createServer as https } from "node:https";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { WebSocket, WebSocketServer } from "ws";
import { isRecord } from "../frontend/protocol.ts";
import { connectBackend } from "./inference.ts";
import { Session, type Send } from "./session.ts";
import catalog from "./catalog.json" with { type: "json" };

const { values } = parseArgs({
  options: {
    host: { type: "string", default: "127.0.0.1" },
    port: { type: "string", default: "8766" },
    socket: { type: "string" },
    cert: { type: "string" },
    key: { type: "string" },
    data: { type: "string", default: ".sessions" },
  },
});
const path = values.socket;
if (!path) throw new Error("--socket required");
mkdirSync(values.data, { recursive: true, mode: 0o700 });
const serve: RequestListener = (req, res) => {
  const url = req.url ?? "";
  if (url === "/api/info") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        model: process.env.MODEL_ID ?? "LiquidAI/LFM3-Audio-2B",
        dtype: "bfloat16",
        tools: catalog,
      }),
    );
    return;
  }
  if (url !== "/" && url !== "/static/style.css" && !/^\/static\/dist\/[a-z-]+\.js$/.test(url)) {
    res.writeHead(404).end();
    return;
  }
  try {
    const body = readFileSync(url === "/" ? "web/index.html" : "web/" + url.slice(8));
    res.writeHead(200, {
      "Content-Type":
        url === "/" ? "text/html; charset=utf-8" : url.endsWith(".css") ? "text/css" : "text/javascript",
      "Cache-Control": "no-cache",
    });
    res.end(body);
  } catch {
    res.writeHead(404).end();
  }
};
const server =
  values.cert && values.key
    ? https({ cert: readFileSync(values.cert), key: readFileSync(values.key) }, serve)
    : http(serve);
const sockets = new WebSocketServer({
  server,
  path: "/ws",
  maxPayload: 65536,
  verifyClient: ({ origin, req }: { origin: string; req: IncomingMessage }) =>
    !origin ||
    origin === "https://" + (req.headers.host ?? "") ||
    origin === "http://" + (req.headers.host ?? ""),
});

interface Slot {
  socket?: WebSocket;
  attached: boolean;
  session?: Session;
  queue: Promise<void>;
  alarm?: NodeJS.Timeout;
  closing: boolean;
}
const slots = new Map<string, Slot>();
function retire(id: string, slot: Slot) {
  if (slot.closing) return;
  slot.closing = true;
  clearTimeout(slot.alarm);
  slot.socket?.close(1011);
  slot.queue = slot.queue
    .then(async () => slot.session?.close())
    .catch(console.error)
    .finally(() => {
      if (slots.get(id) === slot) slots.delete(id);
    });
}

sockets.on("connection", (socket) => {
  socket.on("error", () => {
    socket.terminate();
  });
  // A random per-tab bearer capability. Keep it out of URLs, logs and filenames.
  if (socket.protocol && !/^lfm\.[0-9a-f-]{36}$/.test(socket.protocol)) {
    socket.close(1008);
    return;
  }
  const id = createHash("sha256")
    .update(socket.protocol || randomUUID())
    .digest("hex");
  const slot: Slot = slots.get(id) ?? { queue: Promise.resolve(), closing: false, attached: false };
  if (slot.closing) {
    socket.close(1013);
    return;
  }
  slots.set(id, slot);
  clearTimeout(slot.alarm);
  slot.socket?.close(4001, "Session moved");
  slot.socket = socket;
  slot.attached = false;
  const emit: Send = (message) => {
    if (!Buffer.isBuffer(message) && message.type === "ready") slot.attached = true;
    if (slot.attached && slot.socket?.readyState === WebSocket.OPEN)
      slot.socket.send(Buffer.isBuffer(message) ? message : JSON.stringify(message));
  };
  const enqueue = (action: () => Promise<void>) => {
    slot.queue = slot.queue
      .then(async () => {
        if (!slot.closing && slot.socket === socket) await action();
      })
      .catch((error: unknown) => {
        console.error(error);
        retire(id, slot);
      });
  };
  enqueue(async () => {
    if (!slot.session) {
      const backend = await connectBackend(path, emit, () => {
        retire(id, slot);
      });
      try {
        slot.session = await Session.open(join(values.data, id + ".sqlite"), backend, emit);
      } catch (error) {
        backend.close();
        throw error;
      }
    }
    await slot.session.attach();
  });
  socket.on("message", (data, binary) => {
    if (!Buffer.isBuffer(data)) return;
    enqueue(async () => {
      const message: unknown = binary ? data : JSON.parse(data.toString());
      if (Buffer.isBuffer(message) || isRecord(message)) await slot.session?.handle(message);
    });
  });
  socket.on("close", () => {
    if (slot.socket !== socket) return;
    delete slot.socket;
    if (!slot.closing)
      slot.alarm = setTimeout(() => {
        retire(id, slot);
      }, 60000);
  });
});
server.listen(Number(values.port), values.host, () => {
  console.log("Pi agent listening", server.address());
});
