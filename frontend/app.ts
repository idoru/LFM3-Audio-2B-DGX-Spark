import { decodeReply, encodeFrames } from "./audio.ts";
import {
  parseMessage,
  type ClientMessage,
  type ServerMessage,
  type Controls,
  type Stats,
} from "./protocol.ts";

function $(id: string): HTMLElement {
  const node = document.getElementById(id);
  if (!node) throw new Error("Missing #" + id);
  return node;
}
function input(id: string): HTMLInputElement {
  const node = $(id);
  if (!(node instanceof HTMLInputElement)) throw new Error("Expected input #" + id);
  return node;
}

function reportError(error: unknown): void {
  alertBox(error instanceof Error ? error.message : "Unexpected browser error");
}
function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string | null, text?: string) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

// ------------------------------------------------------------------ UI helpers
const log = $("log");
const orb = $("orb");
const voiceState = $("voiceState");
type Message = ReturnType<typeof addMsg>;
const msgs = new Map<number, Message & { meta: HTMLSpanElement }>(); // turn -> {root, bubble, meta}
const cards = new Map<string, HTMLElement>();
let liveUser: Message | null = null; // the user bubble being transcribed

function scrollDown() {
  const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 160;
  if (nearBottom) log.scrollTop = log.scrollHeight;
}
function addMsg(role: "user" | "assistant", text = "", via?: string) {
  document.getElementById("empty")?.remove();
  const root = el("div", `msg ${role}`);
  const bubble = el("div", "bubble", text);
  root.append(bubble);
  if (via) root.append(el("span", "via", via));
  log.append(root);
  log.scrollTop = log.scrollHeight;
  return { root, bubble };
}
function setOrb(state: "speaking" | "hearing" | "thinking" | "listening" | "idle", label: string) {
  orb.dataset.state = state;
  voiceState.textContent = label;
}
function fmtMs(v: number | null | undefined) {
  return v == null ? "–" : `${v} ms`;
}

type Timer = Controls["timers"][number] & { fired: boolean; ringing: boolean };
let timers: Timer[] = [];

const ui = {
  renderTodos(todos: Controls["todos"]) {
    const ul = $("todos");
    ul.replaceChildren();
    if (!todos.length) ul.append(el("li", "muted", "Nothing yet"));
    todos.forEach((t, i) => {
      const li = el("li", t.done ? "done" : "");
      const cb = el("input");
      cb.type = "checkbox";
      cb.checked = t.done;
      cb.addEventListener("change", () => {
        send({ type: "toggle", index: i });
      });
      li.append(cb, el("span", null, t.text));
      ul.append(li);
    });
  },
  setVolume(v: number) {
    input("volume").valueAsNumber = v;
    $("volLabel").textContent = String(v);
    player.setVolume(v);
  },
};
$("todoClear").addEventListener("click", () => {
  send({ type: "clear" });
});

function restoreControls(s: Controls) {
  ui.renderTodos(s.todos);
  ui.setVolume(s.volume);
  document.documentElement.dataset.theme = s.mode;
  if (CSS.supports("color", s.accent)) document.documentElement.style.setProperty("--accent", s.accent);
  const existing = new Map(timers.map((t) => [t.id, t]));
  timers = s.timers.map((t) => existing.get(t.id) ?? { ...t, fired: Date.now() >= t.endsAt, ringing: false });
  renderTimers();
}

function renderTimers() {
  const ul = $("timers");
  ul.replaceChildren();
  if (!timers.length) ul.append(el("li", "muted", "No timers"));
  for (const t of timers) {
    const left = Math.max(0, Math.round((t.endsAt - Date.now()) / 1000));
    const li = el("li", "timer" + (t.fired ? " finished" : "") + (t.ringing ? " ringing" : ""));
    const mm = String(Math.floor(left / 60)).padStart(2, "0");
    const ss = String(left % 60).padStart(2, "0");
    li.append(el("span", null, t.label), el("span", "left", t.fired ? "done" : `${mm}:${ss}`));
    ul.append(li);
  }
}
setInterval(() => {
  for (const t of timers) {
    if (!t.fired && Date.now() >= t.endsAt) {
      t.fired = t.ringing = true;
      chime();
      setTimeout(() => {
        t.ringing = false;
      }, 4000);
    }
  }
  if (timers.length) renderTimers();
}, 250);

// ------------------------------------------------------------------ playback (24 kHz)
class Player {
  private graph: { ctx: AudioContext; gain: GainNode; analyser: AnalyserNode } | undefined;
  private nextTime = 0;
  private readonly sources = new Set<AudioBufferSourceNode>();
  dropBelow = 0;

  ensure() {
    if (this.graph) return this.graph;
    const ctx = new AudioContext({ sampleRate: 24000 });
    const gain = ctx.createGain();
    gain.gain.value = input("volume").valueAsNumber / 100;
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    gain.connect(analyser).connect(ctx.destination);
    this.graph = { ctx, gain, analyser };
    return this.graph;
  }

  get analyser() {
    return this.graph?.analyser;
  }
  setVolume(volume: number) {
    if (this.graph) this.graph.gain.gain.value = volume / 100;
  }
  playing() {
    return this.graph !== undefined && this.graph.ctx.currentTime < this.nextTime - 0.02;
  }
  push(turn: number, samples: Float32Array<ArrayBuffer>) {
    if (turn <= this.dropBelow) return;
    const { ctx, gain } = this.ensure();
    const buf = ctx.createBuffer(1, samples.length, 24000);
    buf.copyToChannel(samples, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(gain);
    const start = Math.max(this.nextTime, ctx.currentTime + 0.12);
    src.start(start);
    this.nextTime = start + buf.duration;
    this.sources.add(src);
    src.onended = () => {
      this.sources.delete(src);
    };
  }
  stop(turn: number) {
    this.dropBelow = Math.max(this.dropBelow, turn);
    for (const source of this.sources) source.stop();
    this.sources.clear();
    if (this.graph) this.nextTime = this.graph.ctx.currentTime;
  }
}
const player = new Player();

function chime() {
  const { ctx } = player.ensure();
  [880, 1320, 880].forEach((hz, i) => {
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.frequency.value = hz;
    g.gain.setValueAtTime(0.0001, ctx.currentTime + i * 0.22);
    g.gain.exponentialRampToValueAtTime(0.25, ctx.currentTime + i * 0.22 + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + i * 0.22 + 0.2);
    o.connect(g).connect(ctx.destination);
    o.start(ctx.currentTime + i * 0.22);
    o.stop(ctx.currentTime + i * 0.22 + 0.22);
  });
}

// ------------------------------------------------------------------ websocket
let ws: WebSocket | undefined;
let currentTurn = 0;
let retry = 0;

const sessionKey = sessionStorage.getItem("lfm.session") ?? crypto.randomUUID();
sessionStorage.setItem("lfm.session", sessionKey);
let ready = false;
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`, "lfm." + sessionKey);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    send({ type: "zone", zone: Intl.DateTimeFormat().resolvedOptions().timeZone });
    currentTurn = 0;
    player.dropBelow = 0;
    msgs.clear();
  };
  ws.onclose = (event) => {
    ready = false;
    player.stop(currentTurn);
    vad.speaking = false;
    vad.out = [];
    vad.preroll = [];
    if (event.code === 4001) {
      sessionStorage.removeItem("lfm.session");
      setConn("Session moved · reload for a new chat", "pill-err");
      return;
    }
    setConn("disconnected", "pill-err");
    setTimeout(connect, Math.min(5000, 500 * 2 ** retry++));
  };
  ws.onmessage = (ev: MessageEvent<unknown>) => {
    try {
      if (ev.data instanceof ArrayBuffer) {
        const { turn, samples } = decodeReply(ev.data);
        player.push(turn, samples);
      } else if (typeof ev.data === "string") {
        handle(parseMessage(ev.data));
      }
    } catch (error) {
      reportError(error);
    }
  };
}
function send(obj: ClientMessage | ArrayBuffer) {
  if (ws?.readyState === WebSocket.OPEN) ws.send(obj instanceof ArrayBuffer ? obj : JSON.stringify(obj));
}
function setConn(text: string, cls: string) {
  const c = $("conn");
  c.textContent = text;
  c.className = `pill ${cls}`;
}
function setCtx(n: number, max = 30000) {
  $("ctxFill").style.width = `${Math.min(100, (100 * n) / max)}%`;
  $("ctxLabel").textContent = `${(n / 1000).toFixed(1)}k / ${max / 1000}k`;
}

function assistantMsg(turn: number) {
  const existing = msgs.get(turn);
  if (existing) return existing;
  const msg = { ...addMsg("assistant"), meta: el("span", "meta") };
  msg.root.append(msg.meta);
  msgs.set(turn, msg);
  return msg;
}

function handle(m: ServerMessage) {
  switch (m.type) {
    case "controls":
      restoreControls(m.state);
      break;
    case "history":
      log.querySelectorAll(".msg,.meta,.tool").forEach((n) => {
        n.remove();
      });
      cards.clear();
      msgs.clear();
      liveUser = null;
      for (const item of m.items) {
        if (item.role === "tool") log.append(el("div", "tool", item.text));
        else addMsg(item.role, item.text);
      }
      log.scrollTop = log.scrollHeight;
      break;
    case "ready":
      ready = true;
      retry = 0;
      input("voiceOut").checked = m.voice;
      setOrb(mic ? "listening" : "idle", mic ? "Listening…" : "Mic off");
      setConn(m.voice ? "ready · voice" : "ready · text-only", "pill-on");
      setCtx(m.context_tokens, m.max_context);
      break;
    case "asr": {
      if (m.cancelled) {
        liveUser?.root.remove();
        liveUser = null;
        break;
      }
      liveUser ??= addMsg("user", "", "🎙 live transcript");
      liveUser.root.classList.add("live");
      if (m.text) liveUser.bubble.textContent += m.text;
      if (m.final) {
        liveUser.bubble.textContent = (m.full ?? liveUser.bubble.textContent).trim() || "(unclear audio)";
        liveUser.root.classList.remove("live");
        const via = liveUser.root.querySelector(".via");
        if (via) via.textContent = `🎙 ${m.audio_s ?? 0}s of speech`;
        liveUser = null;
      }
      scrollDown();
      break;
    }
    case "turn_start":
      currentTurn = m.turn;
      assistantMsg(m.turn);
      setOrb("thinking", "Thinking…");
      break;
    case "text":
      if (m.turn <= player.dropBelow) break;
      assistantMsg(m.turn).bubble.textContent += m.delta;
      scrollDown();
      break;
    case "tool_round":
      break;
    case "tool_call": {
      const msg = assistantMsg(m.turn);
      const quiet = m.name === "answer_from_knowledge";
      const chip = el("div", quiet ? "tool quiet" : "tool");
      chip.append(
        el("span", "name", quiet ? "🧠 " + m.name : "⚙ " + m.name + "(" + JSON.stringify(m.arguments) + ")"),
      );
      if (!quiet) {
        chip.classList.add("pending");
        cards.set(m.id, chip);
      }
      msg.root.insertBefore(chip, msg.bubble);
      scrollDown();
      break;
    }
    case "tool_result": {
      const card = cards.get(m.id);
      if (card) {
        card.classList.remove("pending");
        card.append(el("span", "res", "→ " + m.text));
        cards.delete(m.id);
      }
      break;
    }
    case "turn_end": {
      for (const card of cards.values()) card.classList.remove("pending");
      cards.clear();
      const msg = assistantMsg(m.turn);
      if (!msg.bubble.textContent && m.text) msg.bubble.textContent = m.text;
      if (!msg.bubble.textContent && msg.root.querySelector(".tool")) msg.bubble.remove();
      if (m.reason === "interrupted") msg.root.classList.add("interrupted");
      const s = m.stats;
      const parts = [];
      if (s.finalize_ms != null) parts.push(`eos→prefill ${s.finalize_ms}ms`);
      if (s.ttft_ms != null) parts.push(`TTFT ${s.ttft_ms}ms`);
      if (s.ttfa_ms != null) parts.push(`first audio ${s.ttfa_ms}ms`);
      if (s.audio_s) parts.push(`${s.audio_s}s speech`);
      if (s.rtf) parts.push(`RTF ${s.rtf}`);
      msg.meta.textContent = parts.join(" · ");
      if (s.context_tokens) setCtx(s.context_tokens);
      showStats(s);
      break;
    }
    case "notice":
      log.append(el("div", "meta", m.message));
      break;
    case "error":
      console.error(m.message);
      log.append(el("div", "meta", `⚠ ${m.message}`));
      break;
  }
}

function showStats(s: Stats) {
  const dl = $("lastStats");
  dl.replaceChildren();
  const rows: [string, number | string][] = [
    ["end-of-speech → prefill done", s.finalize_ms != null ? `${s.finalize_ms} ms` : "–"],
    ["time to first token", fmtMs(s.ttft_ms)],
    ["time to first audio", fmtMs(s.ttfa_ms)],
    ["speech generated", s.audio_s ? `${s.audio_s} s` : "–"],
    ["real-time factor", s.rtf ?? "–"],
    ["context tokens", s.context_tokens ?? "–"],
  ];
  for (const [k, v] of rows) dl.append(el("dt", null, k), el("dd", null, String(v)));
}

// ------------------------------------------------------------------ microphone + VAD
let mic: { ctx: AudioContext; stream: MediaStream; node: AudioWorkletNode } | undefined;
const vad = {
  speaking: false,
  noise: 0.004,
  hot: 0,
  quiet: 0,
  voicedMs: 0,
  startedAt: 0,
  preroll: new Array<Float32Array>(),
  out: new Array<Float32Array>(),
};
let pttDown = false;
const mode = () => document.querySelector<HTMLInputElement>('input[name="mode"]:checked')?.value;

async function startMic() {
  if (!window.isSecureContext) {
    alertBox("The microphone needs HTTPS (or http://localhost). Start the server with --ssl-cert/--ssl-key.");
    return;
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  const ctx = new AudioContext();
  try {
    await ctx.audioWorklet.addModule(new URL("./mic-worklet.js", import.meta.url));
    const source = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, "mic-processor");
    const sink = ctx.createGain();
    sink.gain.value = 0;
    source.connect(node).connect(sink).connect(ctx.destination);
    await player.ensure().ctx.resume();
    node.port.onmessage = (event: MessageEvent<unknown>) => {
      if (event.data instanceof Float32Array) onFrame(event.data);
    };
    mic = { ctx, stream, node };
  } catch (error) {
    for (const track of stream.getTracks()) track.stop();
    await ctx.close();
    throw error;
  }
  $("micBtn").textContent = "Stop mic";
  $("micBtn").classList.add("live");
  setOrb("listening", mode() === "vad" ? "Listening…" : "Hold Space to talk");
}

function stopMic() {
  if (vad.speaking) endSpeech();
  if (!mic) return;
  mic.node.port.close();
  for (const track of mic.stream.getTracks()) track.stop();
  mic.ctx.close().catch(reportError);
  mic = undefined;
  pttDown = false;
  vad.preroll.length = 0;
  vad.hot = 0;
  $("micBtn").textContent = "Start mic";
  $("micBtn").classList.remove("live");
  setOrb("idle", "Mic off");
}

function alertBox(text: string) {
  log.append(el("div", "meta", `⚠ ${text}`));
  log.scrollTop = log.scrollHeight;
}

function flushOut() {
  if (!vad.out.length) return;
  send(encodeFrames(vad.out));
  vad.out = [];
}

function beginSpeech() {
  vad.speaking = true;
  vad.quiet = 0;
  vad.voicedMs = 0;
  vad.startedAt = performance.now();
  // barge-in: stop whatever the assistant is saying; the server cancels generation on speech_start
  player.stop(currentTurn);
  send({ type: "speech_start" });
  vad.out = vad.preroll.splice(0);
  flushOut();
  setOrb("hearing", "Hearing you…");
}

function endSpeech() {
  vad.speaking = false;
  flushOut();
  if (vad.voicedMs < 200) {
    send({ type: "speech_cancel" });
    setOrb("listening", mode() === "vad" ? "Listening…" : "Hold Space to talk");
    return;
  }
  send({ type: "speech_end" });
  setOrb("thinking", "Thinking…");
}

function onFrame(frame: Float32Array) {
  if (!ready) return;
  let sum = 0;
  for (const sample of frame) sum += sample * sample;
  const rms = Math.sqrt(sum / frame.length);
  $("micLevel").style.width = `${Math.min(100, rms * 600)}%`;

  if (mode() === "ptt") {
    if (pttDown && !vad.speaking) beginSpeech();
    if (vad.speaking) {
      vad.out.push(frame);
      vad.voicedMs += 20;
      if (vad.out.length >= 5) flushOut();
      if (!pttDown) endSpeech();
    }
    return;
  }

  const playing = player.playing();
  if (!vad.speaking) {
    vad.preroll.push(frame);
    if (vad.preroll.length > 15) vad.preroll.shift(); // 300 ms of pre-roll
    if (playing && !input("bargeIn").checked) {
      vad.hot = 0;
      return;
    }
    const startThr = Math.max(0.012, vad.noise * 3) * (playing ? 2.5 : 1);
    if (rms > startThr) vad.hot++;
    else {
      vad.hot = 0;
      vad.noise = Math.max(0.001, vad.noise * 0.98 + rms * 0.02);
    }
    if (vad.hot >= 3) beginSpeech();
    return;
  }

  vad.out.push(frame);
  if (vad.out.length >= 5) flushOut(); // 100 ms packets
  const endThr = Math.max(0.008, vad.noise * 2);
  if (rms < endThr) vad.quiet += 20;
  else {
    vad.quiet = 0;
    vad.voicedMs += 20;
  }
  const silenceMs = Number(input("silence").value);
  if (vad.quiet >= silenceMs || performance.now() - vad.startedAt > 30000) endSpeech();
}

// ------------------------------------------------------------------ orb animation
function animate() {
  let level = 0;
  if (vad.speaking) level = Math.min(1, parseFloat($("micLevel").style.width || "0") / 100);
  else if (player.playing() && player.analyser) {
    const data = new Uint8Array(player.analyser.fftSize);
    player.analyser.getByteTimeDomainData(data);
    let s = 0;
    for (const v of data) s += ((v - 128) / 128) ** 2;
    level = Math.min(1, Math.sqrt(s / data.length) * 5);
    if (orb.dataset.state !== "speaking") setOrb("speaking", "Speaking…");
  } else if (orb.dataset.state === "speaking") {
    setOrb(
      mic ? "listening" : "idle",
      mic ? (mode() === "vad" ? "Listening…" : "Hold Space to talk") : "Mic off",
    );
  }
  orb.style.setProperty("--level", level.toFixed(3));
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);

// ------------------------------------------------------------------ controls
$("micBtn").addEventListener("click", () => {
  if (mic) {
    stopMic();
    return;
  }
  const button = $("micBtn");
  button.setAttribute("disabled", "");
  startMic()
    .finally(() => {
      button.removeAttribute("disabled");
    })
    .catch(reportError);
});
$("stopBtn").addEventListener("click", interrupt);
function interrupt() {
  player.stop(currentTurn);
  send({ type: "interrupt" });
}
$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input("textIn").value.trim();
  if (!text || !ready) return;
  player.ensure().ctx.resume().catch(reportError);
  player.stop(currentTurn);
  addMsg("user", text, "⌨ typed");
  send({ type: "text", text });
  input("textIn").value = "";
});
input("volume").addEventListener("input", () => {
  ui.setVolume(input("volume").valueAsNumber);
  send({ type: "volume", value: input("volume").valueAsNumber });
});
input("silence").addEventListener("input", () => {
  $("silLabel").textContent = `${input("silence").value}ms`;
});
$("resetBtn").addEventListener("click", () => {
  player.stop(currentTurn);
  log.replaceChildren();
  liveUser = null;
  msgs.clear();
  send({ type: "reset", voice: input("voiceOut").checked });
});
input("voiceOut").addEventListener("change", () => {
  $("resetBtn").click();
});
for (const radio of document.querySelectorAll('input[name="mode"]')) {
  radio.addEventListener("change", () => {
    if (mic) setOrb("listening", mode() === "vad" ? "Listening…" : "Hold Space to talk");
  });
}
window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement && e.target.type === "text") return;
  if (e.code === "Space" && mode() === "ptt" && mic) {
    e.preventDefault();
    pttDown = true;
  }
  if (e.code === "Escape") interrupt();
});
window.addEventListener("keyup", (e) => {
  if (e.code === "Space") pttDown = false;
});
orb.addEventListener("pointerdown", () => {
  if (mode() === "ptt" && mic) pttDown = true;
});
window.addEventListener("pointerup", () => {
  pttDown = false;
});

connect();
