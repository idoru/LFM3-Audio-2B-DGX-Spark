# LFM3-Audio-2B on DGX Spark: live voice chat + browser tools

[LiquidAI/LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) running locally in **BF16** on an
NVIDIA GB10 (DGX Spark, aarch64, CUDA 13). It covers text, ASR, TTS, interleaved text and speech, tool calling,
and live streaming audio. A web demo does hands-free voice chat and runs tool calls in the browser.

![demo](docs/demo.png)

## Run it

On a DGX Spark with a CUDA 13 driver, install [uv](https://docs.astral.sh/uv/getting-started/installation/)
and make sure OpenSSL is available. From the repository root, run

```bash
./run.sh
```

The launcher uses `uv run --locked --no-dev` to create a Python 3.12 environment in `.venv/` and install
the runtime dependencies from `uv.lock`. The Linux ARM64 PyTorch wheel on PyPI includes CUDA 13 support.
To install dependencies ahead of time, run `uv sync --locked --no-dev`. The first launch generates a
self-signed certificate in `certs/` and downloads the model if needed.

Open `https://<spark-ip>:8766` and accept the self-signed certificate. Browsers only allow the microphone
over HTTPS or `localhost`. Click **Start mic** and talk. You can also type.

- **Hands-free:** a browser-side VAD with 300 ms pre-roll. End-of-speech defaults to 700 ms of silence and is adjustable.
- **Push-to-talk:** hold <kbd>Space</kbd> or press and hold the orb.
- **Barge-in:** off by default, because speaker echo would interrupt the assistant. Turn it on with headphones. **Stop**/<kbd>Esc</kbd> always works.
- **Spoken replies** toggle: off switches to a text-only session that still has tools.

### Example tools (executed in the browser, `web/tools.js`)
| tool | what it does |
|---|---|
| `get_weather(city)` | live weather via Open-Meteo, fetched by the browser |
| `get_current_time()` | browser local time and time zone |
| `set_timer(seconds, label)` | countdown in the side panel, with a chime when it finishes |
| `add_todo(item)` / `list_todos()` | to-do list kept in localStorage |
| `set_volume(volume)` | assistant voice volume |
| `set_theme(mode, accent)` | light/dark mode and accent color |
| `answer_from_knowledge()` | server-side routing tool, see the notes below |

## How the live pipeline works

```
mic ─AudioWorklet (resample → 16 kHz)─▶ VAD ─100 ms Int16 packets─▶ WebSocket
                                                                      │
   GPU worker thread (single, FIFO)  ◀────────────────────────────────┘
   ├─ prefill_audio(): causal encoder → LM KV cache, *while the user is still talking*
   ├─ transcribe_live(): live captions from the same audio (0.96 s chunks)
   └─ on speech_end: generate() with the cache, starting from "<|im_end|>\n<|im_start|>assistant\n"
        ├─ text streamer  ──▶ text deltas
        ├─ audio streamer ──▶ LiquidCodec streaming decode (2 frames first, then 4) ──▶ 24 kHz PCM
        └─ <tool_call> parsed ─▶ browser runs the tool ─▶ <tool_response> appended ─▶ generate again
```

Each conversation keeps **one persistent KV cache**, so each turn is appended rather than re-encoding the history.
Tool results, barge-in and multi-turn memory all work on that cache.

## Measured on GB10 (BF16, eager PyTorch, no CUDA graphs)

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

## Python quality checks

Run the same checks as the `Python quality` job from the repository root. The first two Ruff commands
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

## Verification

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
| `scripts/browser_test.py out/fake_mic.wav` | Headless Chromium with a WAV as the microphone drives the real UI. Timer, theme, live Tokyo weather and a general question all happen in the page. |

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
7. On the Spark, `uv pip check` flags `nvidia-cusparselt-cu13==0.8.1` because its ARM64 wheel uses
   `sbsa` in its internal platform tag. uv may reinstall it on each run. PyTorch detected cuSPARSELt
   and the model loaded on the GB10 with this wheel.
