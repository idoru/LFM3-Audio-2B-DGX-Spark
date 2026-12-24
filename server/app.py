"""Private inference socket. Each connection owns one disposable, incremental GPU cache."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import struct
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .engine import MAX_CONTEXT, Engine, Session

log = logging.getLogger("lfm3.inference")
app = FastAPI()


class Inference:
    def __init__(self, ws: WebSocket, engine: Engine) -> None:
        self.ws = ws
        self.engine = engine
        self.loop = asyncio.get_running_loop()
        self.out: asyncio.Queue[dict[str, object] | bytes] = asyncio.Queue()
        self._session: Session | None = None
        self.cancel = threading.Event()
        self.task: asyncio.Task[None] | None = None

    @property
    def session(self) -> Session:
        if self._session is None:
            raise RuntimeError("reset required")
        return self._session

    def emit(self, msg: dict[str, object] | bytes) -> None:
        self.loop.call_soon_threadsafe(self.out.put_nowait, msg)

    async def sender(self) -> None:
        while True:
            msg = await self.out.get()
            if isinstance(msg, bytes):
                await self.ws.send_bytes(msg)
            else:
                await self.ws.send_json(msg)

    async def gpu[R, **P](self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        return await asyncio.wrap_future(self.engine.submit(fn, *args, **kwargs))

    async def reset(self, data: dict) -> None:
        self._session = await self.gpu(self.engine.new_session, data["tools"], voice=data["voice"])
        await self.gpu(self.engine.restore, self.session, data["history"])
        self.emit(
            {
                "type": "ready",
                "voice": self.session.voice,
                "context_tokens": self.session.length,
                "max_context": MAX_CONTEXT,
                "tools": [t["name"] for t in data["tools"]],
            }
        )

    def speech_audio(self, data: bytes) -> None:
        if not self.session.in_audio:
            return
        pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        self.engine.submit(self.engine.push_audio, self.session, pcm).add_done_callback(self._asr_done)

    def _asr_done(self, fut: Future[str]) -> None:
        if fut.cancelled():
            return
        if error := fut.exception():
            self.emit({"type": "error", "message": f"audio: {error}"})
        elif text := fut.result():
            self.emit({"type": "asr", "text": text, "final": False})

    async def generate(self, data: dict) -> None:
        header = struct.pack("<I", data["turn"])

        def on_text(delta: str) -> None:
            self.emit({"type": "text", "turn": data["turn"], "delta": delta})

        def on_audio(pcm: np.ndarray) -> None:
            self.emit(header + (pcm * 32767).astype("<i2").tobytes())

        try:
            if "text" in data:
                await self.gpu(self.engine.add_user_text, self.session, data["text"])
            if "results" in data:
                await self.gpu(self.engine.add_tool_results, self.session, data["results"])
            result = await self.gpu(self.engine.generate, self.session, self.cancel, on_text, on_audio)
            self.emit({"type": "generated", **result})
        except Exception as e:
            log.exception("generation failed")
            self.emit({"type": "error", "message": str(e)})

    async def handle_message(self, data: dict) -> None:
        kind = data["type"]
        if kind == "interrupt":
            self.cancel.set()
            return
        if self.task is not None:
            await self.task
            self.task = None
        if kind == "reset":
            await self.reset(data)
        elif kind == "speech_start":
            await self.gpu(self.engine.begin_audio, self.session)
        elif kind == "speech_end":
            start = time.perf_counter()
            tail = await self.gpu(self.engine.end_audio, self.session)
            self.emit(
                {
                    "type": "asr",
                    "text": tail,
                    "final": True,
                    "full": self.session.asr_text.strip(),
                    "audio_s": round(self.session.audio_seconds, 2),
                    "finalize_ms": round((time.perf_counter() - start) * 1000),
                }
            )
        elif kind == "generate":
            self.cancel.clear()
            self.task = asyncio.create_task(self.generate(data))
        else:
            raise ValueError("Unknown inference command")


@app.websocket("/inference")
async def inference(ws: WebSocket) -> None:
    await ws.accept()
    client = Inference(ws, app.state.engine)
    sender = asyncio.create_task(client.sender())
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                client.speech_audio(msg["bytes"])
            else:
                await client.handle_message(json.loads(msg["text"]))
    except WebSocketDisconnect:
        pass
    finally:
        client.cancel.set()
        sender.cancel()
        with suppress(asyncio.CancelledError, WebSocketDisconnect):
            await sender


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--model", default=os.environ.get("MODEL_ID", "LiquidAI/LFM3-Audio-2B"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    engine = Engine(args.model)
    app.state.engine = engine
    engine.submit(engine.warmup).result()
    uvicorn.run(app, uds=args.socket, ws_max_size=8 * 1024 * 1024, ws_ping_timeout=None)


if __name__ == "__main__":
    main()
