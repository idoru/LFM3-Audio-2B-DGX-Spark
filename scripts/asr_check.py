"""Transcribe WAV files with LFM3-Audio-2B (used to check that streamed reply audio is intelligible).
Also synthesizes extra test prompts: uv run --locked python scripts/asr_check.py --tts "text" out/name.wav"""

import sys

import soundfile as sf
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

mid = "LiquidAI/LFM3-Audio-2B"
model = AutoModelForMultimodalLM.from_pretrained(
    mid, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
).eval()
proc = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
codec = proc.audio_tokenizer.to("cuda").eval()
args = sys.argv[1:]
while args and args[0] == "--tts":
    text, path, args = args[1], args[2], args[3:]
    conv = [
        {"role": "system", "content": "Perform TTS in American English using a male voice."},
        {"role": "user", "content": text},
        {"role": "assistant", "content": "<|audio_start|>"},
    ]
    inp = proc.apply_chat_template(
        conv, continue_final_message=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to("cuda")
    with torch.no_grad():
        o = model.generate(
            **inp,
            max_new_tokens=512,
            audio_temperature=1.0,
            audio_top_k=128,
            audio_repetition_penalty=1.1,
            audio_repetition_window=4096,
            return_dict_in_generate=True,
        )
        sf.write(
            path,
            codec.decode(o.audio_codes[:1, :, : o.audio_lengths[0]]).audio_values[0].float().cpu().numpy(),
            24000,
        )
    print("TTS ->", path)
for path in args:
    conv = [
        {"role": "system", "content": "Perform ASR in English."},
        {"role": "user", "content": [{"type": "audio", "audio": path}]},
    ]
    inp = proc.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to("cuda")
    with torch.no_grad():
        o = model.generate(
            **inp,
            max_new_tokens=512,
            suppress_mixed=True,
            suppress_audio_out=True,
            return_dict_in_generate=True,
        )
    print(
        f"ASR {path}: {proc.decode(o.sequences[0, inp['input_ids'].shape[1] :], skip_special_tokens=True)!r}"
    )
