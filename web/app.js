import { createTools, runTool } from "/static/tools.js";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

// ------------------------------------------------------------------ UI helpers
const log = $("log");
const orb = $("orb");
const voiceState = $("voiceState");
const msgs = new Map(); // turn -> {root, bubble, meta}
let liveUser = null; // the user bubble being transcribed

function scrollDown() {
  const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 160;
  if (nearBottom) log.scrollTop = log.scrollHeight;
}
function addMsg(role, text = "", via = null) {
  $("empty")?.remove();
  const root = el("div", `msg ${role}`);
  const bubble = el("div", "bubble", text);
  root.append(bubble);
  if (via) root.append(el("span", "via", via));
  log.append(root);
  log.scrollTop = log.scrollHeight;
  return { root, bubble };
}
function setOrb(state, label) {
  orb.dataset.state = state;
  voiceState.textContent = label;
}
function fmtMs(v) { return v == null ? "–" : `${v} ms`; }

const ui = {
  renderTodos(todos) {
    const ul = $("todos");
    ul.replaceChildren();
    if (!todos.length) ul.append(el("li", "muted", "Nothing yet"));
    todos.forEach((t, i) => {
      const li = el("li", t.done ? "done" : "");
      const cb = el("input");
      cb.type = "checkbox";
      cb.checked = t.done;
      cb.addEventListener("change", () => ui.onTodoToggle(i));
      li.append(cb, el("span", null, t.text));
      ul.append(li);
    });
  },
  timers: [],
  addTimer(t) {
    ui.timers.push(t);
    renderTimers();
  },
  setVolume(v) {
    $("volume").value = v;
    $("volLabel").textContent = v;
    if (player.gain) player.gain.gain.value = v / 100;
  },
  setThemeMode(mode) {
    document.documentElement.dataset.theme = mode;
  },
  setAccent(color) {
    document.documentElement.style.setProperty("--accent", color);
  },
};
$("todoClear").addEventListener("click", () => ui.onTodoClear());
const tools = createTools(ui);

function renderTimers() {
  const ul = $("timers");
  ul.replaceChildren();
  if (!ui.timers.length) ul.append(el("li", "muted", "No timers"));
  for (const t of ui.timers) {
    const left = Math.max(0, Math.round((t.endsAt - Date.now()) / 1000));
    const li = el("li", "timer" + (t.fired ? " finished" : "") + (t.ringing ? " ringing" : ""));
    const mm = String(Math.floor(left / 60)).padStart(2, "0");
    const ss = String(left % 60).padStart(2, "0");
    li.append(el("span", null, t.label), el("span", "left", t.fired ? "done" : `${mm}:${ss}`));
    ul.append(li);
  }
}
setInterval(() => {
  for (const t of ui.timers) {
    if (!t.fired && Date.now() >= t.endsAt) {
      t.fired = t.ringing = true;
      chime();
      setTimeout(() => { t.ringing = false; }, 4000);
    }
  }
  if (ui.timers.length) renderTimers();
}, 250);

// ------------------------------------------------------------------ playback (24 kHz)
const player = {
  ctx: null, gain: null, analyser: null, nextTime: 0, sources: new Set(), dropBelow: 0,
  ensure() {
    if (this.ctx) return;
    this.ctx = new AudioContext({ sampleRate: 24000 });
    this.gain = this.ctx.createGain();
    this.gain.gain.value = Number($("volume").value) / 100;
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 512;
    this.gain.connect(this.analyser).connect(this.ctx.destination);
  },
  playing() {
    return this.ctx && this.ctx.currentTime < this.nextTime - 0.02;
  },
  push(turn, pcm16) {
    if (turn <= this.dropBelow) return;
    this.ensure();
    const f = new Float32Array(pcm16.length);
    for (let i = 0; i < pcm16.length; i++) f[i] = pcm16[i] / 32768;
    const buf = this.ctx.createBuffer(1, f.length, 24000);
    buf.copyToChannel(f, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.gain);
    const start = Math.max(this.nextTime, this.ctx.currentTime + 0.12);
    src.start(start);
    this.nextTime = start + buf.duration;
    this.sources.add(src);
    src.onended = () => this.sources.delete(src);
  },
  stop(turn) {
    this.dropBelow = Math.max(this.dropBelow, turn);
    for (const s of this.sources) { try { s.stop(); } catch { /* already stopped */ } }
    this.sources.clear();
    if (this.ctx) this.nextTime = this.ctx.currentTime;
  },
};

function chime() {
  player.ensure();
  const ctx = player.ctx;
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
let ws = null;
let currentTurn = 0;
let awaitingReply = false;
let retry = 0;

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { retry = 0; };
  ws.onclose = () => {
    setConn("disconnected", "pill-err");
    setTimeout(connect, Math.min(5000, 500 * 2 ** retry++));
  };
  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) {
      const turn = new DataView(ev.data).getUint32(0, true);
      player.push(turn, new Int16Array(ev.data, 4));
      return;
    }
    handle(JSON.parse(ev.data));
  };
}
function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(typeof obj === "string" || obj instanceof ArrayBuffer ? obj : JSON.stringify(obj));
}
function setConn(text, cls) {
  const c = $("conn");
  c.textContent = text;
  c.className = `pill ${cls}`;
}
function setCtx(n, max = 30000) {
  $("ctxFill").style.width = `${Math.min(100, (100 * n) / max)}%`;
  $("ctxLabel").textContent = `${(n / 1000).toFixed(1)}k / ${max / 1000}k`;
}

function assistantMsg(turn) {
  if (!msgs.has(turn)) {
    const m = addMsg("assistant");
    m.meta = el("span", "meta");
    m.root.append(m.meta);
    msgs.set(turn, m);
  }
  return msgs.get(turn);
}

async function handle(m) {
  switch (m.type) {
    case "ready":
      setConn(m.voice ? "ready · voice" : "ready · text-only", "pill-on");
      setCtx(m.context_tokens, m.max_context);
      break;
    case "asr": {
      if (m.cancelled) { liveUser?.root.remove(); liveUser = null; break; }
      if (!liveUser) liveUser = addMsg("user", "", "🎙 live transcript");
      liveUser.root.classList.add("live");
      if (m.text) liveUser.bubble.textContent += m.text;
      if (m.final) {
        liveUser.bubble.textContent = (m.full || liveUser.bubble.textContent).trim() || "(unclear audio)";
        liveUser.root.classList.remove("live");
        liveUser.root.querySelector(".via").textContent = `🎙 ${m.audio_s}s of speech`;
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
    case "tool_call": {
      const msg = assistantMsg(m.turn);
      if (m.server) {
        // resolved on the server (general-knowledge routing); show it quietly
        const chip = el("div", "tool quiet");
        chip.append(el("span", "name", `🧠 ${m.name}${m.arguments.topic ? ` · ${m.arguments.topic}` : ""}`));
        msg.root.insertBefore(chip, msg.bubble);
        break;
      }
      const card = el("div", "tool pending");
      card.append(el("span", "name", `⚙ ${m.name}(${JSON.stringify(m.arguments)})`), el("span", "res"));
      msg.root.insertBefore(card, msg.bubble);
      scrollDown();
      const result = await runTool(tools, m.name, m.arguments);
      card.classList.remove("pending");
      card.querySelector(".res").textContent = `→ ${JSON.stringify(result)}`;
      send({ type: "tool_result", id: m.id, result });
      break;
    }
    case "turn_end": {
      awaitingReply = false;
      const msg = assistantMsg(m.turn);
      if (!msg.bubble.textContent && m.text) msg.bubble.textContent = m.text;
      if (!msg.bubble.textContent && msg.root.querySelector(".tool")) msg.bubble.remove();
      if (m.reason === "interrupted") msg.root.classList.add("interrupted");
      const s = m.stats || {};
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

function showStats(s) {
  const dl = $("lastStats");
  dl.replaceChildren();
  const rows = [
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
const mic = { ctx: null, stream: null, node: null, on: false };
const vad = {
  speaking: false, noise: 0.004, hot: 0, quiet: 0, voicedMs: 0, startedAt: 0, preroll: [], out: [],
};
let pttDown = false;
const mode = () => document.querySelector('input[name="mode"]:checked').value;

async function startMic() {
  if (!window.isSecureContext) {
    alertBox("The microphone needs HTTPS (or http://localhost). Start the server with --ssl-cert/--ssl-key.");
    return;
  }
  mic.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  mic.ctx = new AudioContext();
  await mic.ctx.audioWorklet.addModule("/static/mic-worklet.js");
  const src = mic.ctx.createMediaStreamSource(mic.stream);
  mic.node = new AudioWorkletNode(mic.ctx, "mic-processor");
  const sink = mic.ctx.createGain();
  sink.gain.value = 0;
  src.connect(mic.node).connect(sink).connect(mic.ctx.destination);
  mic.node.port.onmessage = (e) => onFrame(e.data);
  mic.on = true;
  player.ensure();
  player.ctx.resume();
  $("micBtn").textContent = "Stop mic";
  $("micBtn").classList.add("live");
  setOrb("listening", mode() === "vad" ? "Listening…" : "Hold Space to talk");
}

function stopMic() {
  if (vad.speaking) endSpeech();
  mic.stream?.getTracks().forEach((t) => t.stop());
  mic.ctx?.close();
  mic.on = false;
  $("micBtn").textContent = "Start mic";
  $("micBtn").classList.remove("live");
  setOrb("idle", "Mic off");
}

function alertBox(text) {
  log.append(el("div", "meta", `⚠ ${text}`));
  log.scrollTop = log.scrollHeight;
}

function flushOut() {
  if (!vad.out.length) return;
  const n = vad.out.reduce((a, f) => a + f.length, 0);
  const pcm = new Int16Array(n);
  let o = 0;
  for (const f of vad.out) {
    for (let i = 0; i < f.length; i++) pcm[o++] = Math.max(-32768, Math.min(32767, Math.round(f[i] * 32767)));
  }
  vad.out = [];
  send(pcm.buffer);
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
  awaitingReply = true;
  setOrb("thinking", "Thinking…");
}

function onFrame(frame) {
  let sum = 0;
  for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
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
    if (playing && !$("bargeIn").checked) { vad.hot = 0; return; }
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
  else { vad.quiet = 0; vad.voicedMs += 20; }
  const silenceMs = Number($("silence").value);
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
    setOrb(mic.on ? "listening" : "idle", mic.on ? (mode() === "vad" ? "Listening…" : "Hold Space to talk") : "Mic off");
  }
  orb.style.setProperty("--level", level.toFixed(3));
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);

// ------------------------------------------------------------------ controls
$("micBtn").addEventListener("click", () => (mic.on ? stopMic() : startMic().catch((e) => alertBox(`Mic error: ${e.message}`))));
$("stopBtn").addEventListener("click", interrupt);
function interrupt() {
  player.stop(currentTurn);
  send({ type: "interrupt" });
}
$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("textIn").value.trim();
  if (!text) return;
  player.ensure();
  player.ctx.resume();
  player.stop(currentTurn);
  addMsg("user", text, "⌨ typed");
  send({ type: "text", text });
  $("textIn").value = "";
  awaitingReply = true;
});
$("volume").addEventListener("input", (e) => ui.setVolume(Number(e.target.value)));
$("silence").addEventListener("input", (e) => { $("silLabel").textContent = `${e.target.value}ms`; });
$("resetBtn").addEventListener("click", () => {
  player.stop(currentTurn);
  log.replaceChildren();
  msgs.clear();
  send({ type: "reset", voice: $("voiceOut").checked });
});
$("voiceOut").addEventListener("change", () => $("resetBtn").click());
document.querySelectorAll('input[name="mode"]').forEach((r) =>
  r.addEventListener("change", () => mic.on && setOrb("listening", mode() === "vad" ? "Listening…" : "Hold Space to talk")),
);
window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement && e.target.type === "text") return;
  if (e.code === "Space" && mode() === "ptt" && mic.on) { e.preventDefault(); pttDown = true; }
  if (e.code === "Escape") interrupt();
});
window.addEventListener("keyup", (e) => {
  if (e.code === "Space") pttDown = false;
});
orb.addEventListener("pointerdown", () => { if (mode() === "ptt" && mic.on) pttDown = true; });
window.addEventListener("pointerup", () => { pttDown = false; });

connect();
