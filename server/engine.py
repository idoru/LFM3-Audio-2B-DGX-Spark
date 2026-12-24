"""LFM3-Audio-2B real-time engine.

One conversation = one `Session` holding a persistent language-model KV cache. Every GPU operation for every
session runs on a single worker thread (`Engine.submit`), so jobs execute strictly in submission order.

Turn layout in the cache (matches the model's chat template):

    <|startoftext|><|im_start|>system\n...<tools>...</tools><|im_end|>\n
    <|im_start|>user\n [<|audio|> x N, streamed in by prefill_audio while the user talks] <|im_end|>\n
    <|im_start|>assistant\n  <tool_call>...</tool_call><|im_end|>\n          (generated)
    <|im_start|>tool\n<tool_response>\n...\n</tool_response><|im_end|>\n
    <|im_start|>assistant\n  <|mixed_start|> text/speech blocks ... <|im_end|>  (generated)
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import import_module

import numpy as np
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, DynamicCache
from transformers.cache_utils import CacheLayerMixin, LinearAttentionCacheLayerMixin
from transformers.generation.streamers import BaseStreamer

log = logging.getLogger("lfm3.engine")

SPEECH_SAMPLING = {
    "audio_temperature": 1.0,
    "audio_top_k": 128,
    "audio_repetition_penalty": 1.1,
    "audio_repetition_window": 4096,
}
VOICE_SYSTEM = "Respond with function calls, and interleaved text and audio.\n\nList of tools:"
TEXT_SYSTEM = "List of tools:"
CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
MAX_CONTEXT = 30_000  # the model supports 32K; leave headroom for one reply


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for name, body in CALL_RE.findall(text):
        args = {}
        for key, value in PARAM_RE.findall(body):
            try:
                args[key] = json.loads(value)
            except json.JSONDecodeError:
                args[key] = value
        calls.append({"name": name.strip(), "arguments": args})
    return calls


def visible_text(text: str) -> str:
    # hide tool-call markup from the chat transcript; it is surfaced as structured tool events instead
    text = CALL_RE.sub("", text)
    cut = text.find("<tool_call>")
    if cut >= 0:
        text = text[:cut]
    # hold back a possible partial "<tool_call>" prefix at the very end
    for k in range(min(len(text), 10), 0, -1):
        if "<tool_call>".startswith(text[-k:]):
            return text[:-k]
    return text


class VoicePrefixRequiredError(Exception):
    """The first sample after transcript replay would start a silent reply."""


class GenerationCancelledError(Exception):
    pass


@dataclass
class Session:
    cache: DynamicCache
    voice: bool = True
    length: int = 0
    restored: bool = False
    pending: str = ""  # text to feed before the next segment (closes the previous turn)
    # streaming user audio
    feat_cache: object = None
    enc_cache: object = None
    asr_state: object = None
    asr_mel: torch.Tensor | None = None
    asr_chunks: int = 0
    asr_text: str = ""
    audio_seconds: float = 0.0
    in_audio: bool = False
    turns: int = 0
    stats: dict = field(default_factory=dict)


class _Streamer(BaseStreamer):
    def __init__(
        self, fn: Callable[[torch.Tensor], None], cancel: threading.Event, *, skip_first: bool
    ) -> None:
        self.fn, self.cancel, self.skip = fn, cancel, skip_first

    def put(self, value: torch.Tensor) -> None:
        if self.cancel.is_set():
            raise GenerationCancelledError
        if self.skip:
            self.skip = False
            return
        self.fn(value)

    def end(self) -> None:
        pass


class Engine:
    def __init__(self, model_id: str = "LiquidAI/LFM3-Audio-2B", device: str = "cuda") -> None:
        self.device = device
        t = time.time()
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=device, trust_remote_code=True
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.codec = self.processor.audio_tokenizer.to(device=device).eval()
        self.tok = self.processor.tokenizer
        self.fe = self.processor.feature_extractor
        self.cfg = self.model.config
        self.embed = self.model.get_input_embeddings()
        self.lm = self.model.model.language_model
        self.voice_starts = {
            self.tok.convert_tokens_to_ids(token)
            for token in ("<tool_call>", "<|mixed_start|>", "<|audio_start|>")
        }
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.asr_chunk_frames = 8 * self.cfg.interleaved_n_audio  # 96 mel frames = 0.96 s
        self.asr_prompt = self._ids(
            "<|startoftext|><|im_start|>system\nPerform live ASR.<|im_end|>\n<|im_start|>assistant\n"
        )
        self.asr_suppress = self.tok.convert_tokens_to_ids(["<|mixed_end|>", "<|endoftext|>"])
        self.asr_stop = self.tok.convert_tokens_to_ids(["<|endoftext|>", "<|im_start|>"])
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
        log.info("model loaded in %.1fs (dtype=%s)", time.time() - t, next(self.model.parameters()).dtype)

    # ---------------------------------------------------------------- plumbing
    def submit[R, **P](self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
        def guarded() -> R:
            with torch.inference_mode():
                return fn(*args, **kwargs)

        return self.executor.submit(guarded)

    def _ids(self, text: str) -> torch.Tensor:
        return self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)

    def _mask(self, n: int) -> torch.Tensor:
        return torch.ones((1, n), dtype=torch.long, device=self.device)

    def _feed_text(self, s: Session, text: str) -> None:
        text = s.pending + text
        s.pending = ""
        if not text:
            return
        ids = self._ids(text)
        n = ids.shape[1]
        self.lm(
            inputs_embeds=self.embed(ids),
            past_key_values=s.cache,
            attention_mask=self._mask(s.length + n),
            position_ids=torch.arange(s.length, s.length + n, device=self.device)[None],
            use_cache=True,
        )
        self._sync_length(s)

    def _sync_length(self, s: Session) -> None:
        # The LFM3 conv layers' single-token decode path updates conv_state in place without advancing
        # `cumulative_length_linear`, so after generate() the conv layers under-report the cache length (and
        # `get_seq_length()` reads layer 0, a conv layer). Take the true length from the attention layers.
        layers = s.cache.layers
        true_len = max(int(layer.get_seq_length()) for layer in layers if isinstance(layer, CacheLayerMixin))
        for layer in layers:
            if isinstance(layer, LinearAttentionCacheLayerMixin):
                layer.cumulative_length_linear.fill_(true_len)
        s.length = true_len

    # ---------------------------------------------------------------- session lifecycle (GPU thread)
    def tool_schemas(self, tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": t} for t in tools]

    def new_session(self, tools: list[dict], *, voice: bool = True) -> Session:
        s = Session(cache=DynamicCache(config=self.cfg.text_config), voice=voice)
        system = self.processor.apply_chat_template(
            [{"role": "system", "content": VOICE_SYSTEM if voice else TEXT_SYSTEM}],
            tools=self.tool_schemas(tools) or None,
            tokenize=False,
        )
        self._feed_text(s, system)
        s.stats["system_tokens"] = s.length
        return s

    # ---------------------------------------------------------------- streaming user audio (GPU thread)
    def begin_audio(self, s: Session) -> None:
        self._feed_text(s, "<|im_start|>user\n")
        s.feat_cache = s.enc_cache = s.asr_state = None
        s.asr_mel = torch.empty((1, self.fe.feature_size, 0), device=self.device)
        s.asr_chunks, s.asr_text, s.audio_seconds, s.in_audio = 0, "", 0.0, True

    def _asr_step(self, s: Session, mel: torch.Tensor, *, is_final: bool) -> str:
        restart = (
            s.asr_state is None or s.asr_chunks >= 25
        )  # new text context every ~24 s, per the model card
        out = self.model.transcribe_live(
            mel,
            s.asr_state,
            input_ids=self.asr_prompt if restart else None,
            is_final=is_final,
            max_new_tokens=96 if is_final else 48,
            suppress_token_ids=self.asr_suppress,
            stop_token_ids=self.asr_stop,
        )
        s.asr_state = out.state
        s.asr_chunks = 1 if restart else s.asr_chunks + 1
        piece = self.tok.decode(out.sequences[0], skip_special_tokens=True)
        s.asr_text += piece
        return piece

    def push_audio(self, s: Session, pcm16k: np.ndarray, *, is_final: bool = False) -> str:
        """Prefill a chunk of 16 kHz mono float32 audio into the LM cache and advance live ASR.

        Returns newly transcribed text (may be empty)."""
        if not s.in_audio or s.asr_mel is None:
            return ""
        s.audio_seconds += len(pcm16k) / 16000
        feats, s.feat_cache = self.fe.stream(pcm16k, s.feat_cache, is_final=is_final)
        mel = feats.input_features.to(self.device)
        if mel.shape[-1] or is_final:
            out = self.model.prefill_audio(
                mel, s.cache, s.enc_cache, attention_mask=self._mask(s.length), is_final=is_final
            )
            s.cache, s.enc_cache = out.past_key_values, out.encoder_cache
            self._sync_length(s)
        new_text = ""
        s.asr_mel = torch.cat((s.asr_mel, mel), dim=-1)
        while s.asr_mel.shape[-1] > self.asr_chunk_frames or (
            not is_final and s.asr_mel.shape[-1] == self.asr_chunk_frames
        ):
            new_text += self._asr_step(s, s.asr_mel[..., : self.asr_chunk_frames], is_final=False)
            s.asr_mel = s.asr_mel[..., self.asr_chunk_frames :]
        if is_final:
            new_text += self._asr_step(s, s.asr_mel, is_final=True)
            s.in_audio = False
        return new_text

    def end_audio(self, s: Session) -> str:
        text = self.push_audio(s, np.zeros(0, dtype=np.float32), is_final=True)
        self._feed_text(s, "<|im_end|>\n")
        return text

    def add_user_text(self, s: Session, text: str) -> None:
        self._feed_text(s, f"<|im_start|>user\n{text}<|im_end|>\n")

    def restore(self, s: Session, history: list[dict[str, str]]) -> None:
        """Prefill committed text and tool history without generating or executing anything."""
        chunks = []
        for message in history:
            role = message["role"]
            if role not in ("user", "assistant", "tool"):
                raise ValueError("Unexpected history role")
            body = message["text"]
            if role == "tool":
                body = f"<tool_response>\n{body}\n</tool_response>"
            chunks.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        self._feed_text(s, "".join(chunks))
        s.restored = bool(history)

    def add_tool_results(self, s: Session, results: list) -> None:
        body = "\n".join(json.dumps(r, ensure_ascii=False) for r in results)
        self._feed_text(s, f"<|im_start|>tool\n<tool_response>\n{body}\n</tool_response><|im_end|>\n")

    def cancel_audio(self, s: Session) -> None:
        """Close an abandoned utterance so that the cache stays valid."""
        if s.in_audio:
            self.push_audio(s, np.zeros(0, dtype=np.float32), is_final=True)
            self._feed_text(s, "<|im_end|>\n")

    # ---------------------------------------------------------------- generation (GPU thread)
    def generate(
        self,
        s: Session,
        cancel: threading.Event,
        on_text: Callable[[str], None],
        on_audio: Callable[[np.ndarray], None],
        max_new_tokens: int = 1500,
    ) -> dict:
        """Generate one assistant message. Text deltas and 24 kHz PCM chunks are delivered through callbacks.

        Returns {"text", "tool_calls", "reason", timings...}."""
        prompt = s.pending + "<|im_start|>assistant\n"
        s.pending = ""
        ids = self._ids(prompt)
        t0 = time.perf_counter()
        first_text: float | None = None
        token_ids: list[int] = []
        emitted = ""  # visible text already sent
        audio = _AudioStream(self, on_audio, t0)

        check_mode = s.restored and s.voice

        def put_text(value: torch.Tensor) -> None:
            nonlocal emitted, first_text
            tid = int(value.reshape(-1)[0])
            # LFM streams a sample before decoding it into the caller's cache. A replay
            # with text-only history can bias the model toward a silent answer. Leave
            # native tool selection alone and replace only a plain-text start.
            if check_mode and not token_ids and tid not in self.voice_starts:
                raise VoicePrefixRequiredError
            token_ids.append(tid)
            if first_text is None:
                first_text = time.perf_counter() - t0
            text = visible_text(self.tok.decode(token_ids, skip_special_tokens=True))
            if len(text) > len(emitted) and text.startswith(emitted):
                on_text(text[len(emitted) :])
                emitted = text

        kwargs = dict(SPEECH_SAMPLING) if s.voice else {"suppress_mixed": True, "suppress_audio_out": True}

        def decode(prefix: torch.Tensor) -> None:
            self.model.generate(
                input_ids=prefix,
                attention_mask=self._mask(s.length + prefix.shape[1]),
                past_key_values=s.cache,
                max_new_tokens=max_new_tokens,
                streamer=_Streamer(put_text, cancel, skip_first=True),
                audio_streamer=_Streamer(audio.put, cancel, skip_first=False),
                return_dict_in_generate=True,
                **kwargs,
            )

        reason = "stop"
        try:
            try:
                decode(ids)
            except VoicePrefixRequiredError:
                check_mode = False
                self._sync_length(s)
                decode(self._ids("<|mixed_start|>"))
        except GenerationCancelledError:
            reason = "interrupted"
        finally:
            if audio.started and reason != "interrupted":
                audio.decode(final=True)
        self._sync_length(s)
        last = token_ids[-1] if token_ids else None
        if last == self.im_end:
            s.pending = "\n"
        else:
            if reason == "stop":
                reason = "length" if len(token_ids) + audio.frame_count >= max_new_tokens else "stop"
            s.pending = "<|im_end|>\n"
        full = self.tok.decode(token_ids, skip_special_tokens=True)
        s.turns += 1
        elapsed = time.perf_counter() - t0
        return {
            "text": visible_text(full) if reason == "interrupted" else CALL_RE.sub("", full).strip(),
            "tool_calls": parse_tool_calls(full) if reason != "interrupted" else [],
            "reason": reason,
            "ttft_ms": None if first_text is None else round(first_text * 1000),
            "ttfa_ms": None if audio.first_audio is None else round(audio.first_audio * 1000),
            "gen_s": round(elapsed, 3),
            "audio_s": round(audio.sample_count / 24000, 3),
            "rtf": round(elapsed / (audio.sample_count / 24000), 3) if audio.sample_count else None,
            "context_tokens": s.length,
        }

    # ---------------------------------------------------------------- misc
    def warmup(self) -> None:
        from server.tools import TOOLS

        s = self.new_session(TOOLS, voice=True)
        self.add_user_text(s, "Say hi in three words.")
        self.generate(s, threading.Event(), lambda _: None, lambda _: None, max_new_tokens=40)
        self.begin_audio(s)
        rng = np.random.default_rng(0)
        for _ in range(12):
            self.push_audio(s, (rng.standard_normal(1600) * 0.01).astype(np.float32))
        self.end_audio(s)
        torch.cuda.synchronize()


class _AudioStream:
    """Buffer codec frames and track output timing for one generation."""

    def __init__(self, engine: Engine, on_audio: Callable[[np.ndarray], None], start: float) -> None:
        self.engine = engine
        self.on_audio = on_audio
        self.start = start
        self.frames: list[torch.Tensor] = []
        self.frame_count = 0
        self.sample_count = 0
        self.first_audio: float | None = None
        self.cache = None

    @property
    def started(self) -> bool:
        return self.cache is not None

    def put(self, codes: torch.Tensor) -> None:
        self.frames.append(codes.to(self.engine.device))
        self.frame_count += 1
        # Decode the first two frames early, then use larger batches for throughput.
        if len(self.frames) >= (2 if self.frame_count <= 2 else 4):
            self.decode(final=False)

    def decode(self, *, final: bool) -> None:
        codec = self.engine.codec
        if self.cache is None:
            module = import_module(type(codec).__module__)
            self.cache = module.LiquidCodecStreamingCache(codec.config)
        if self.cache.finished:
            return
        codes = (
            torch.stack(self.frames, dim=-1)[None]
            if self.frames
            else torch.zeros(
                (1, self.engine.cfg.num_codebooks, 0), dtype=torch.long, device=self.engine.device
            )
        )
        self.frames.clear()
        wav = codec.decode(codes, streaming_cache=self.cache, finalize=final).audio_values[0]
        if wav.numel():
            pcm = wav.float().clamp(-1, 1).cpu().numpy()
            self.sample_count += len(pcm)
            if self.first_audio is None:
                self.first_audio = time.perf_counter() - self.start
            self.on_audio(pcm)
