# LFM3-Audio-2B on DGX Spark: live voice chat with Pi Durable

[LiquidAI/LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) running locally in **BF16** on an
NVIDIA GB10 (DGX Spark, aarch64, CUDA 13). It covers text, ASR, TTS, interleaved text and speech, tool calling,
and live streaming audio. The [Pi Durable](https://github.com/earendil-works/pi/tree/main/packages/durable)
agent runs locally on the Spark. The browser captures and plays audio, displays transcripts and renders tool state.

![demo](docs/demo.png)

## Run it

On a DGX Spark with a CUDA 13 driver, install [uv](https://docs.astral.sh/uv/getting-started/installation/)
plus Node.js 24 or newer with npm. Make sure OpenSSL is available. From the repository root, run

```bash
./run.sh
```

The launcher installs the locked npm dependencies when needed and compiles the browser modules to `web/dist/`.
It uses `uv run --locked --no-dev` to create a Python 3.13 environment in `.venv/` and install
the runtime dependencies from `uv.lock`. The Linux ARM64 PyTorch wheel on PyPI includes CUDA 13 support.
To install dependencies ahead of time, run `uv sync --locked --no-dev`. The first launch generates a
self-signed certificate in `certs/` and downloads the model if needed.

If you previously ran the demo with Python 3.12, stop the server before upgrading. On the next launch,
uv recreates the project's `.venv/` with Python 3.13. Packages installed manually in the old environment
will need to be reinstalled.

Open `https://<spark-ip>:8766` and accept the self-signed certificate. Browsers only allow the microphone
over HTTPS or `localhost`. Click **Start mic** and talk. You can also type.

- **Hands-free:** a browser-side VAD with 300 ms pre-roll. End-of-speech defaults to 700 ms of silence and is adjustable.
- **Push-to-talk:** hold <kbd>Space</kbd> or press and hold the orb.
- **Barge-in:** off by default, because speaker echo would interrupt the assistant. Turn it on with headphones. **Stop**/<kbd>Esc</kbd> always works.
- **Spoken replies** toggle: off switches to a text-only session that still has tools.

### Sessions and recovery

The Node gateway serves the UI and WebSocket endpoint. It uses Pi Durable 1.11.0, a local Pi AI
provider and one SQLite database per session. The Python worker loads the model once and serves
inference over a Unix socket inside a private temporary directory. Use `HOST` and `PORT` to change
the listener, `MODEL_ID` for another compatible model and `./run.sh --data /path/to/state` to choose
the database directory. Use one gateway per data directory.

- A tab keeps a random session key in `sessionStorage` and sends it as a WebSocket subprotocol.
  Reloading that tab or reconnecting restores the conversation. A fresh independent tab starts a new one.
  Protect the key like a password. A second connection with the same key takes over the session.
- The agent keeps the live GPU cache for 60 seconds after disconnect. A reload during generation
  waits for the submitted turn to finish. A recording that never reached end of speech is discarded.
- After eviction or a restart, the worker prefills the active transcript, tool calls and results in order.
  Recovery preserves conversational context using ASR text. Acoustic details and the exact GPU cache are
  lost. In-flight work is stopped on cold open, so an interrupted reply may be incomplete. Completed
  actions are never executed by history replay. A crash between an effect and its result can leave the
  effect visible in the panel without a corresponding confirmation.
- Reset and changing spoken replies start a new model context. Timers, to-dos and display preferences
  stay with the session. Timer deadlines are absolute. The browser chimes while open and shows elapsed
  timers as done on reload. Old browser-local to-dos are not uploaded.
- The default `.sessions/` directory stores transcripts, tools and panel state on disk, without raw PCM.
  Reset keeps older records. Closing a tab loses its key but leaves the database on disk. To erase all
  saved history, stop the gateway and remove its session directory. There is no account login or automatic
  expiry. Bind the demo to a trusted network.

### Agent tools

`agent/catalog.json` defines the schemas for Pi validation and the LFM prompt. `agent/tools.ts`
registers the tools and stores panel state in a Pi session document. The browser sends manual control
edits and its time zone. Tool results come from the agent.


| tool | what it does |
|---|---|
| `get_weather(city)` | live weather via Open-Meteo, fetched by the agent |
| `get_current_time()` | browser local time and time zone |
| `set_timer(seconds, label)` | countdown in the side panel, with a chime when it finishes |
| `add_todo(item)` / `list_todos()` | session to-do list in SQLite |
| `set_volume(volume)` | assistant voice volume |
| `set_theme(mode, accent)` | light/dark mode and accent color |
| `answer_from_knowledge()` | server-side routing tool, see the notes below |

## How the live pipeline works

```
mic ─AudioWorklet (resample → 16 kHz)─▶ VAD ─100 ms Int16 packets─▶ WebSocket
                                                                      │
   GPU worker thread (single, FIFO)  ◀── Unix socket ◀── Pi gateway ◀──┘
   ├─ prefill_audio(): causal encoder → LM KV cache, *while the user is still talking*
   ├─ transcribe_live(): live captions from the same audio (0.96 s chunks)
   └─ on speech_end: generate() with the cache, starting from "<|im_end|>\n<|im_start|>assistant\n"
        ├─ text streamer  ──▶ text deltas
        ├─ audio streamer ──▶ LiquidCodec streaming decode (2 frames first, then 4) ──▶ 24 kHz PCM
        └─ <tool_call> parsed ─▶ Pi runs the tool ─▶ <tool_response> appended ─▶ generate again
```

The agent submits the final caption for durable history while the live model uses the already-prefilled
audio. The provider sends only new typed input or ordered tool results to that cache. Text and PCM stream
immediately. Stop and barge-in abort the Pi run, cancel the GPU streamer and rebuild the cache from committed
context. If text-only replay biases a voice turn toward a silent answer, the worker replaces the first plain
text sample with LFM's mixed-mode prefix before decoding it. Tool calls keep their native format.

## Measured on GB10 (BF16, eager PyTorch, no CUDA graphs)

The table gives the original engine baseline. A spoken timer request through Pi on the Spark took
866 ms from speech end to first audio in a local WebSocket run, including the tool round.

| metric | value |
|---|---|
| model load | ~27 s; 1.98 B params |
| end-of-speech → audio prefill finalized | 75–190 ms |
| time to first text token | 21–23 ms |
| time to first decoded audio | ~210 ms (325 ms on the first turn) |
| end-of-speech → first audio byte at client, no tool | **~410 ms** |
| end-of-speech → first audio byte at client, 1 tool round trip | 600–970 ms |
| speech generation real-time factor | 0.42–0.45 (≈2.3× faster than playback) |
| live ASR | 4.2 s of audio transcribed in 0.5 s |

## GitHub Actions

The Python and TypeScript quality jobs run on every push, pull request update and merge queue entry.
Both workflows also support manual runs. The Ubuntu job checks the launcher with Bash and ShellCheck
and runs the TypeScript and browser checks below. The macOS job runs Python checks and a CPU integration
suite using Chromium, the compiled client, the Pi gateway, SQLite and the Python inference socket.
A scripted engine supplies the model responses and silent PCM frames. The suite checks microphone
input, tool execution, barge-in, repeated reloads and a crash during a tool round. It reads the timer
name from the restored tool result.

To reproduce the launcher and CPU integration checks locally, install Node.js 24+, uv and ShellCheck
and run these commands from the repository root.

```bash
bash -n run.sh
shellcheck run.sh
npm ci --ignore-scripts
npm run build
uv run --locked playwright install --only-shell chromium
uv run --locked python -m unittest discover -s tests -p integration.py -v
```

Real inference, ASR, speech quality, VAD with recorded speech and GPU timing still require the
[hardware verification steps](#verification).

## Python quality checks

Run the Python-only portion of the `Python quality` job from the repository root. The first two Ruff commands
need only the lint tools. Type checks and tests use the locked project dependencies, including Playwright.
The tests run on CPU without downloading the model.

```bash
uv lock --check
uv run --locked --only-group lint ruff check .
uv run --locked --only-group lint ruff format --check .
uv run --locked --group lint ty check
uv run --locked --group lint python -m unittest discover -s tests -v
```

Ruff checks imports, type annotations, async code, security, and complexity across all Python files.
Use `uv run --locked --only-group lint ruff format .` to apply formatting. Fix type warnings before
submitting a pull request. Keep `pyproject.toml` and `uv.lock` in sync when changing dependencies.

## TypeScript quality checks

Node runs the TypeScript agent in `agent/` directly. Edit browser modules in `frontend/` and run
`npm run build` to update `web/dist/`. The gateway serves these ES modules under `/static/dist/`.
The browser uses DOM APIs and an AudioWorklet.

```bash
npm ci --ignore-scripts
npm run check
```

The `TypeScript quality` job checks strict types, runs type-aware ESLint with zero warnings allowed,
checks formatting, builds the browser modules, and runs the Node tests. Both languages check the same
messages and PCM bytes in `tests/protocol.json`. Recovery tests use real Pi SQLite storage, a scripted
inference backend and subprocesses that exit at two different tool commit boundaries. Application
types are strict. The agent skips dependency declaration checking because Chord declarations currently
conflict with `exactOptionalPropertyTypes`. The browser build checks declarations.

To verify the compiled client in Chromium, run the following after building. The test uses a fake
microphone and a simulated WebSocket peer, so it needs no model, GPU, or running demo.

```bash
uv run --locked --only-group dev playwright install --only-shell chromium
uv run --locked --only-group dev python -m unittest discover -s tests -p browser_smoke.py -v
```

## Verification

For a real browser recovery test, build the client and install Chromium as above. In a private directory
start an inference worker, then run the second command from a separate terminal with the same socket path.

```bash
mkdir -p -m 700 out/recovery
uv run --locked python -m server.app --socket "$PWD/out/recovery/model.sock"
uv run --locked python scripts/recovery_test.py "$PWD/out/recovery/model.sock"
```

The test starts its own loopback gateway and temporary SQLite directory. It reloads Chromium twice,
kills that gateway during a tool round, restarts it on the same port and verifies the remembered timer
name, streamed audio, to-do state, reset, voice mode and isolation across tabs.

Run the scripts from the repository root. The smoke test writes `out/tts_question.wav` for the engine
and WebSocket tests. Use a writable cache for the model's Python modules.

```bash
export HF_MODULES_CACHE="$PWD/.hf_modules"
uv run --locked python scripts/smoke_test.py
uv run --locked python scripts/engine_test.py
```

With the demo running in another terminal, run the WebSocket and browser tests. The browser test needs
a microphone recording at `out/fake_mic.wav` and Chromium from the Playwright development dependency.

```bash
uv run --locked python scripts/ws_client_test.py out/tts_question.wav
uv run --locked python scripts/asr_check.py out/e2e_reply*.wav
export PLAYWRIGHT_BROWSERS_PATH=.pw-browsers
uv run --locked playwright install chromium
uv run --locked python scripts/browser_test.py out/fake_mic.wav
```

| script | what it proves |
|---|---|
| `scripts/smoke_test.py` | Every model-card mode in BF16: TTS, ASR, text chat, voice chat, tool calls, live ASR. TTS→ASR round trip is exact. |
| `scripts/engine_test.py` | Streamed mic audio, tool rounds, and multi-turn memory ("What city did I ask about?" → Paris). |
| `scripts/ws_client_test.py out/tts_question.wav` | Acts as the browser over the WebSocket in real time: spoken turn, typed turn and barge-in. |
| `scripts/asr_check.py out/e2e_reply*.wav` | Transcribes the **streamed** reply audio back to the generated text, word for word. |
| `scripts/browser_test.py out/fake_mic.wav` | Headless Chromium with a WAV as the microphone drives the real UI. The browser shows agent tool updates and plays streamed speech. |

## Notes / gotchas found along the way

1. **Cache length bug when reusing a cache.** The LFM3 conv layers' single-token path updates `conv_state` in place
   but never advances `cumulative_length_linear`. `get_seq_length()` reads layer 0, which is a conv layer, so after any
   `generate()` (or a `prefill_audio()` that completes one token) the cache under-reports its length. Every
   later `prefill_audio`/`generate` then fails with *"attention_mask must cover exactly the tokens…"*. One-shot model-card
   examples never hit this. `Engine._sync_length` resyncs the counter from the attention layers after every call.
2. **Tool mode refuses general questions.** With the model-card system prompt
   (`Respond with function calls, and interleaved text and audio.\n\nList of tools:`), the model answers questions like
   "fun fact about octopuses" with "I don't have a tool for that". A preamble or a changed prompt didn't fix it.
   What works is an escape-hatch tool, `answer_from_knowledge`, which the model picks reliably for chit-chat and
   facts. The server answers it with `{"mode":"general_knowledge","allowed":true,"next_step":"Respond to the user with
   interleaved text and audio."}`. The wording matters: `"ok"` or plain-instruction results make the model call the tool again.
3. `~/.cache/huggingface/modules` was root-owned on this box, so `run.sh` sets `HF_MODULES_CACHE=./.hf_modules`.
4. Port 8443 is taken by Tailscale here, so the demo uses **8766**. Override with `PORT=...`.
5. The causal-conv1d CUDA kernel isn't available for sm_121, so transformers falls back to PyTorch. Real-time
   performance is still comfortable. `torch.compile`/CUDA graphs around the decode step would be the next speedup.
6. One GPU worker thread serves every connection. Two simultaneous users would share it, taking turns job by job.
