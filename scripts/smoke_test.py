"""End-to-end check of every LFM3-Audio-2B mode on the local GPU in BF16.

TTS -> ASR round trip, text chat, interleaved voice chat (audio in, text+audio out),
tool calling, and live (streaming) ASR. Writes WAVs to ./out/.
"""

import json
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = os.environ.get("MODEL_ID", "LiquidAI/LFM3-Audio-2B")
OUT = "out"
Path(OUT).mkdir(exist_ok=True)
device = "cuda"


class SpeechOptions(TypedDict):
    audio_temperature: float
    audio_top_k: int
    audio_repetition_penalty: float
    audio_repetition_window: int


SPEECH: SpeechOptions = {
    "audio_temperature": 1.0,
    "audio_top_k": 128,
    "audio_repetition_penalty": 1.1,
    "audio_repetition_window": 4096,
}

t0 = time.time()
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map=device, trust_remote_code=True
).eval()
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
codec = processor.audio_tokenizer.to(device=device).eval()
print(
    f"loaded in {time.time() - t0:.1f}s; dtype={next(model.parameters()).dtype}; "
    f"params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B"
)


def run(
    conversation: Sequence[dict],
    prefill: str | None = None,
    tools: Sequence[dict] | None = None,
    **gen: object,
) -> tuple[str, np.ndarray | None]:
    if prefill is not None:
        conversation = [*conversation, {"role": "assistant", "content": prefill}]
    inputs = processor.apply_chat_template(
        conversation,
        tools=tools,
        add_generation_prompt=prefill is None,
        continue_final_message=prefill is not None,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    torch.cuda.synchronize()
    t = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, return_dict_in_generate=True, **gen)
    torch.cuda.synchronize()
    dt = time.time() - t
    n = out.sequences.shape[1] - inputs["input_ids"].shape[1]
    text = processor.decode(out.sequences[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    wav = None
    if out.audio_lengths[0] > 0:
        with torch.no_grad():
            wav = (
                codec.decode(out.audio_codes[:1, :, : out.audio_lengths[0]])
                .audio_values[0]
                .float()
                .cpu()
                .numpy()
            )
    frames = int(out.audio_lengths[0])
    print(
        f"  [{n} slots, {frames} audio frames ({frames * 0.08:.2f}s audio) "
        f"in {dt:.2f}s = {dt / max(n, 1) * 1000:.1f} ms/slot]"
    )
    return text, wav


def save(name: str, wav: np.ndarray) -> str:
    path = f"{OUT}/{name}.wav"
    sf.write(path, wav, 24_000)
    return path


print("\n== TTS ==")
text, wav = run(
    [
        {"role": "system", "content": "Perform TTS in American English using a female voice."},
        {
            "role": "user",
            "content": "What's the weather like in Paris today, and should I bring an umbrella?",
        },
    ],
    prefill="<|audio_start|>",
    max_new_tokens=512,
    **SPEECH,
)
if wav is None:
    raise RuntimeError("TTS produced no audio")
q_path = save("tts_question", wav)
print("  wrote", q_path, f"{len(wav) / 24000:.2f}s")

print("\n== ASR of the TTS output ==")
text, _ = run(
    [
        {"role": "system", "content": "Perform ASR in English."},
        {"role": "user", "content": [{"type": "audio", "audio": q_path}]},
    ],
    max_new_tokens=256,
    suppress_mixed=True,
    suppress_audio_out=True,
)
print("  ->", text)

print("\n== Text chat ==")
text, _ = run(
    [{"role": "user", "content": "In one sentence, what is a liquid neural network?"}],
    prefill="<think></think>",
    max_new_tokens=128,
    suppress_mixed=True,
    suppress_audio_out=True,
)
print("  ->", text)

print("\n== Voice chat (audio in -> interleaved text+audio out) ==")
text, wav = run(
    [
        {"role": "system", "content": "Respond with interleaved text and audio."},
        {"role": "user", "content": [{"type": "audio", "audio": q_path}]},
    ],
    prefill="<|mixed_start|>",
    max_new_tokens=1024,
    **SPEECH,
)
print("  ->", text)
if wav is None:
    raise RuntimeError("Voice chat produced no audio")
print("  wrote", save("voice_chat_reply", wav), f"{len(wav) / 24000:.2f}s")

print("\n== Tool calling (spoken request) ==")
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }
]
conv: list[dict] = [
    {
        "role": "system",
        "content": "Respond with function calls, and interleaved text and audio.\n\nList of tools:",
    },
    {"role": "user", "content": [{"type": "audio", "audio": q_path}]},
]
text, _ = run(conv, tools=tools, max_new_tokens=512, **SPEECH)
print("  ->", repr(text))
m = re.search(r"<function=([^>\n]+)>(.*?)</function>", text, re.DOTALL)
if m:
    args = dict(re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", m.group(2), re.DOTALL))
    conv += [
        {
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": {"name": m.group(1), "arguments": args}}],
        },
        {
            "role": "tool",
            "content": json.dumps({"city": args.get("city"), "condition": "light rain", "temp_c": 14}),
        },
    ]
    text, wav = run(conv, tools=tools, max_new_tokens=1024, **SPEECH)
    print("  after tool result ->", text)
    if wav is not None:
        print("  wrote", save("tool_reply", wav))

print("\n== Live ASR (100 ms chunks) ==")
tok = processor.tokenizer
chunk_frames = 8 * model.config.interleaved_n_audio
prompt = tok(
    "<|startoftext|><|im_start|>system\nPerform live ASR.<|im_end|>\n<|im_start|>assistant\n",
    add_special_tokens=False,
    return_tensors="pt",
).input_ids.to(device)
suppress = tok.convert_tokens_to_ids(["<|mixed_end|>", "<|endoftext|>"])
stop = tok.convert_tokens_to_ids(["<|endoftext|>", "<|im_start|>"])
state, fcache, pieces = None, None, []
mel = torch.empty((1, processor.feature_extractor.feature_size, 0), device=device)


def live(frames: torch.Tensor, state: object, *, is_final: bool = False) -> object:
    o = model.transcribe_live(
        frames,
        state,
        input_ids=prompt if state is None else None,
        is_final=is_final,
        max_new_tokens=96 if is_final else 48,
        suppress_token_ids=suppress,
        stop_token_ids=stop,
    )
    pieces.append(tok.decode(o.sequences[0], skip_special_tokens=True))
    return o.state


wave16, _ = librosa.load(q_path, sr=16_000)
t = time.time()
for s in range(0, len(wave16), 1600):
    f, fcache = processor.feature_extractor.stream(wave16[s : s + 1600], fcache)
    mel = torch.cat((mel, f.input_features.to(device)), -1)
    while mel.shape[-1] >= chunk_frames:
        state = live(mel[..., :chunk_frames], state)
        mel = mel[..., chunk_frames:]
f, fcache = processor.feature_extractor.stream([], fcache, is_final=True)
mel = torch.cat((mel, f.input_features.to(device)), -1)
while mel.shape[-1] > chunk_frames:
    state = live(mel[..., :chunk_frames], state)
    mel = mel[..., chunk_frames:]
live(mel, state, is_final=True)
print(f"  pieces={pieces}")
print(f"  -> {''.join(pieces)!r}  ({time.time() - t:.2f}s for {len(wave16) / 16000:.2f}s of audio)")
