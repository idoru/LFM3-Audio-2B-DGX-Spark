"""Test the engine: stream a WAV in 100 ms chunks as if from a mic, then exercise tools."""

import sys
import threading
import time
from collections.abc import Callable

sys.path.insert(0, ".")
import librosa
import numpy as np
import soundfile as sf

from server.engine import Engine
from server.tools import TOOLS

eng = Engine()


def run[R, **P](fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
    return eng.submit(fn, *args, **kwargs).result()


run(eng.warmup)
s = run(eng.new_session, TOOLS, voice=True)
print("system tokens:", s.length)


def turn(label: str) -> dict:
    chunks, text = [], []
    r = run(eng.generate, s, threading.Event(), text.append, chunks.append)
    print(
        f"[{label}] reason={r['reason']} ttft={r['ttft_ms']}ms ttfa={r['ttfa_ms']}ms "
        f"audio={r['audio_s']}s rtf={r['rtf']} ctx={r['context_tokens']}"
    )
    print("   streamed text:", "".join(text))
    print("   tool calls:", r["tool_calls"])
    if chunks:
        sf.write(f"out/{label}.wav", np.concatenate(chunks), 24000)
    return r


def say(path: str) -> None:
    wav, _ = librosa.load(path, sr=16000)
    run(eng.begin_audio, s)
    parts = [run(eng.push_audio, s, wav[i : i + 1600]) for i in range(0, len(wav), 1600)]
    t = time.perf_counter()
    parts.append(run(eng.end_audio, s))
    print(
        f"   live ASR: {''.join(parts)!r}  (end-of-speech finalize {1000 * (time.perf_counter() - t):.0f} ms)"
    )


say("out/tts_question.wav")
r = turn("turn1")
while r["tool_calls"]:
    run(eng.add_tool_results, s, [{"city": "Paris", "condition": "light rain", "temp_c": 14}])
    r = turn("turn1_after_tool")
run(eng.add_user_text, s, "Thanks! Set a timer for five minutes to remind me to leave.")
r = turn("turn2")
while r["tool_calls"]:
    run(eng.add_tool_results, s, [{"ok": True, "timer_id": 1, "seconds": 300}])
    r = turn("turn2_after_tool")
run(eng.add_user_text, s, "What city did I ask about earlier?")
turn("turn3")
