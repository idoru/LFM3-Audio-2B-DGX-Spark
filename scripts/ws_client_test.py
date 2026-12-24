"""End-to-end test of the running demo server, acting exactly like the browser does.

Streams a WAV file over the WebSocket in real time (20 ms frames, 100 ms packets, as the mic would),
mocks tool results, saves the streamed 24 kHz audio, and reports latencies.

    uv run --locked python scripts/ws_client_test.py --url wss://localhost:8766/ws out/tts_question.wav
"""

import argparse
import asyncio
import json
import ssl
import time

import librosa
import numpy as np
import soundfile as sf
from websockets.asyncio.client import ClientConnection, connect

FAKE_TOOLS = {
    "get_weather": lambda a: {"city": a.get("city"), "condition": "light rain", "temperature_c": 14},
    "get_current_time": lambda _: {"local_time": "Friday, December 11, 2026 at 3:45 PM", "time_zone": "UTC"},
    "set_timer": lambda a: {"ok": True, "timer_id": 1, "seconds": a.get("seconds")},
    "add_todo": lambda _: {"ok": True, "count": 1},
    "list_todos": lambda _: {"items": []},
    "set_volume": lambda a: {"ok": True, "volume": a.get("volume")},
    "set_theme": lambda a: {"ok": True, **a},
}


async def turn(ws: ClientConnection, out_wav: str) -> tuple[str, dict, np.ndarray]:
    """Collect one assistant reply (including tool rounds). Returns (text, stats, audio)."""
    audio, text = [], ""
    t0 = time.perf_counter()
    first_audio = None
    while True:
        msg = await asyncio.wait_for(ws.recv(), 120)
        if isinstance(msg, bytes):
            if first_audio is None:
                first_audio = time.perf_counter() - t0
            audio.append(np.frombuffer(msg[4:], dtype="<i2"))
            continue
        m = json.loads(msg)
        if m["type"] == "asr":
            print(f"   asr{' FINAL' if m['final'] else ''}: {m.get('full', m['text'])!r}")
        elif m["type"] == "text":
            text += m["delta"]
        elif m["type"] == "tool_call" and m.get("server"):
            print(f"   server tool {m['name']}({m['arguments']})")
        elif m["type"] == "tool_call":
            result = FAKE_TOOLS[m["name"]](m["arguments"])
            print(f"   tool_call {m['name']}({m['arguments']}) -> {result}")
            await ws.send(json.dumps({"type": "tool_result", "id": m["id"], "result": result}))
        elif m["type"] == "turn_end":
            pcm = np.concatenate(audio) if audio else np.zeros(0, dtype=np.int16)
            if len(pcm):
                sf.write(out_wav, pcm, 24000)
            print(f"   reply: {text!r}")
            print(
                f"   stats: {m['stats']}  | client-side first audio byte after speech_end: "
                f"{None if first_audio is None else round(first_audio * 1000)} ms, "
                f"{len(pcm) / 24000:.2f}s audio"
            )
            return text, m["stats"], pcm
        elif m["type"] == "error":
            print("   ERROR", m["message"])


async def speak(ws: ClientConnection, path: str) -> None:
    wav, _ = librosa.load(path, sr=16000)
    wav = np.concatenate(
        [wav, np.zeros(int(0.7 * 16000), dtype=np.float32)]
    )  # trailing silence like VAD sees
    await ws.send(json.dumps({"type": "speech_start"}))
    pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2")
    for i in range(0, len(pcm), 1600):  # 100 ms packets in real time
        await ws.send(pcm[i : i + 1600].tobytes())
        await asyncio.sleep(0.1)
    await ws.send(json.dumps({"type": "speech_end"}))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--url", default="wss://localhost:8766/ws")
    args = ap.parse_args()
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    async with connect(args.url, ssl=ctx if args.url.startswith("wss") else None, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        print("ready:", ready)
        print("\n== spoken turn ==")
        await speak(ws, args.wav)
        await turn(ws, "out/e2e_reply1.wav")
        print("\n== typed turn ==")
        await ws.send(json.dumps({"type": "text", "text": "Also add 'pack an umbrella' to my to-do list."}))
        await turn(ws, "out/e2e_reply2.wav")
        print("\n== barge-in: interrupt a long answer after 1.5 s ==")
        await ws.send(json.dumps({"type": "text", "text": "Tell me a long story about a lighthouse keeper."}))
        t = time.perf_counter()
        while time.perf_counter() - t < 1.5:
            await asyncio.wait_for(ws.recv(), 30)
        await speak(ws, args.wav)
        # drain until the interrupted turn and the new one both end
        ends = 0
        while ends < 1:
            msg = await asyncio.wait_for(ws.recv(), 60)
            if isinstance(msg, str):
                m = json.loads(msg)
                if m["type"] == "turn_end":
                    print(f"   first turn ended: reason={m['reason']}")
                    ends += 1
        await turn(ws, "out/e2e_reply3.wav")


asyncio.run(main())
