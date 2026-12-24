"""FastAPI + WebSocket server for the LFM3-Audio-2B live voice demo.

Protocol (one WebSocket per conversation, /ws):

client -> server
  binary                      16 kHz mono Int16 PCM mic audio (only between speech_start and speech_end)
  {"type":"speech_start"}     user started talking: interrupts any assistant turn, opens a user audio turn
  {"type":"speech_end"}       user stopped talking: finalize prefill, then generate the reply
  {"type":"speech_cancel"}    false trigger: close the user turn without replying
  {"type":"text","text":..}   typed user message
  {"type":"tool_result","id":..,"result":..}
  {"type":"interrupt"}        stop the assistant
  {"type":"reset","voice":bool}

server -> client
  binary                      [uint32 turn id][Int16 PCM 24 kHz] assistant speech
  {"type":"ready", ...} {"type":"asr","text":..,"final":bool} {"type":"turn_start","turn":n}
  {"type":"text","turn":n,"delta":..} {"type":"tool_call","turn":n,"id":..,"name":..,"arguments":..}
  {"type":"turn_end","turn":n,"reason":..,"stats":{..}} {"type":"error","message":..}
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import struct
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .engine import MAX_CONTEXT, Engine, Session
from .tools import SERVER_TOOLS, TOOLS

log = logging.getLogger("lfm3.app")
WEB = Path(__file__).resolve().parent.parent / "web"
TOOL_TIMEOUT_S = 20


class DemoApp(FastAPI):
    engine: Engine | None = None


app = DemoApp()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/info")
async def info() -> dict[str, object]:
    engine = app.engine
    return {"model": engine.model.name_or_path if engine else None, "dtype": "bfloat16", "tools": TOOLS}


app.mount("/static", StaticFiles(directory=WEB), name="static")


class Conversation:
    def __init__(self, ws: WebSocket, engine: Engine) -> None:
        self.ws = ws
        self.engine = engine
        self.loop = asyncio.get_running_loop()
        self.out: asyncio.Queue[dict[str, object] | bytes] = asyncio.Queue()
        self._session: Session | None = None
        self.voice = True
        self.turn = 0
        self.turn_task: asyncio.Task[None] | None = None
        self.cancel: threading.Event | None = None
        self.tool_waiters: dict[str, asyncio.Future[object]] = {}
        self.speaking = False
        self.speech_t0 = 0.0

    @property
    def session(self) -> Session:
        if self._session is None:
            raise RuntimeError("Conversation has not been initialized")
        return self._session

    # ------------------------------------------------------------- output
    def emit(self, msg: dict[str, object] | bytes) -> None:
        """Thread-safe: queue a JSON dict or binary frame for the client."""
        self.loop.call_soon_threadsafe(self.out.put_nowait, msg)

    async def sender(self) -> None:
        while True:
            msg = await self.out.get()
            if isinstance(msg, bytes):
                await self.ws.send_bytes(msg)
            else:
                await self.ws.send_text(json.dumps(msg))

    async def gpu[R, **P](self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        return await asyncio.wrap_future(self.engine.submit(fn, *args, **kwargs))

    # ------------------------------------------------------------- session
    async def reset(self, *, voice: bool = True) -> None:
        await self.stop_turn()
        self.voice = voice
        self._session = await self.gpu(self.engine.new_session, TOOLS, voice=voice)
        self.emit(
            {
                "type": "ready",
                "voice": voice,
                "tools": [t["name"] for t in TOOLS],
                "context_tokens": self.session.length,
                "max_context": MAX_CONTEXT,
            }
        )

    async def stop_turn(self) -> None:
        if self.cancel is not None:
            self.cancel.set()
        for fut in list(self.tool_waiters.values()):
            if not fut.done():
                fut.cancel()
        self.tool_waiters.clear()
        if self.turn_task is not None and not self.turn_task.done():
            with suppress(asyncio.CancelledError):
                await self.turn_task
        self.turn_task = None

    async def ensure_room(self) -> None:
        if self.session.length > MAX_CONTEXT:
            self.emit({"type": "notice", "message": "Context full - starting a fresh conversation."})
            await self.reset(voice=self.voice)

    # ------------------------------------------------------------- user input
    async def speech_start(self) -> None:
        await self.stop_turn()
        await self.ensure_room()
        self.speaking = True
        self.speech_t0 = time.perf_counter()
        await self.gpu(self.engine.begin_audio, self.session)

    async def speech_audio(self, data: bytes) -> None:
        if not self.speaking:
            return
        pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        # GPU jobs run in FIFO order; don't block the socket reader on them
        fut = self.engine.submit(self.engine.push_audio, self.session, pcm)
        fut.add_done_callback(self._asr_done)

    def _asr_done(self, fut: Future[str]) -> None:
        if fut.cancelled():
            return
        error = fut.exception()
        if error is not None:
            log.error("push_audio failed", exc_info=error)
            self.emit({"type": "error", "message": f"audio: {error}"})
        elif text := fut.result():
            self.emit({"type": "asr", "text": text, "final": False})

    async def speech_end(self) -> None:
        if not self.speaking:
            return
        self.speaking = False
        t = time.perf_counter()
        tail = await self.gpu(self.engine.end_audio, self.session)
        self.emit(
            {
                "type": "asr",
                "text": tail,
                "final": True,
                "full": self.session.asr_text.strip(),
                "audio_s": round(self.session.audio_seconds, 2),
            }
        )
        self.start_turn(finalize_ms=round((time.perf_counter() - t) * 1000))

    async def speech_cancel(self) -> None:
        if self.speaking:
            self.speaking = False
            await self.gpu(self.engine.cancel_audio, self.session)
            self.emit({"type": "asr", "text": "", "final": True, "cancelled": True})

    async def user_text(self, text: str) -> None:
        await self.stop_turn()
        await self.ensure_room()
        await self.gpu(self.engine.add_user_text, self.session, text)
        self.start_turn()

    # ------------------------------------------------------------- assistant turn
    def start_turn(self, **extra: int) -> None:
        self.cancel = threading.Event()
        self.turn_task = asyncio.create_task(self.run_turn(self.cancel, extra))

    async def run_turn(self, cancel: threading.Event, extra: dict[str, int]) -> None:
        self.turn += 1
        turn = self.turn
        header = struct.pack("<I", turn)
        self.emit({"type": "turn_start", "turn": turn})

        def on_text(delta: str) -> None:
            self.emit({"type": "text", "turn": turn, "delta": delta})

        def on_audio(pcm: np.ndarray) -> None:
            self.emit(header + (pcm * 32767).astype("<i2").tobytes())

        try:
            for _ in range(6):  # tool-call rounds
                result = await self.gpu(self.engine.generate, self.session, cancel, on_text, on_audio)
                stats = {k: v for k, v in result.items() if k not in ("text", "tool_calls")} | extra
                if not result["tool_calls"] or cancel.is_set():
                    self.emit(
                        {
                            "type": "turn_end",
                            "turn": turn,
                            "reason": result["reason"],
                            "text": result["text"],
                            "stats": stats,
                        }
                    )
                    return
                self.emit({"type": "tool_round", "turn": turn, "stats": stats})
                results = []
                for call in result["tool_calls"]:
                    results.append(await self._call_tool(call, turn, cancel))
                    if cancel.is_set():
                        break
                if cancel.is_set():
                    self.emit(
                        {"type": "turn_end", "turn": turn, "reason": "interrupted", "text": "", "stats": {}}
                    )
                    return
                await self.gpu(self.engine.add_tool_results, self.session, results)
            self.emit(
                {"type": "turn_end", "turn": turn, "reason": "tool_loop_limit", "text": "", "stats": {}}
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("turn failed")
            self.emit({"type": "error", "message": f"generation failed: {e}"})
            self.emit({"type": "turn_end", "turn": turn, "reason": "error", "text": "", "stats": {}})

    async def _call_tool(self, call: dict, turn: int, cancel: threading.Event) -> object:
        call_id = uuid.uuid4().hex[:8]
        message = {"type": "tool_call", "turn": turn, "id": call_id, **call}
        if call["name"] in SERVER_TOOLS:
            result = SERVER_TOOLS[call["name"]](call["arguments"])
            self.emit({**message, "server": True, "result": result})
            return result

        fut = self.loop.create_future()
        self.tool_waiters[call_id] = fut
        self.emit(message)
        try:
            return await asyncio.wait_for(fut, TOOL_TIMEOUT_S)
        except TimeoutError:
            return {"error": f"{call['name']} timed out"}
        except asyncio.CancelledError:
            if not cancel.is_set():
                raise
            # stop_turn cancelled the pending browser request.
            return None
        finally:
            self.tool_waiters.pop(call_id, None)

    def tool_result(self, call_id: str, result: object) -> None:
        fut = self.tool_waiters.get(call_id)
        if fut is not None and not fut.done():
            fut.set_result(result)

    async def handle_message(self, data: dict) -> None:
        kind = data.get("type")
        if kind == "speech_start":
            await self.speech_start()
        elif kind == "speech_end":
            await self.speech_end()
        elif kind == "speech_cancel":
            await self.speech_cancel()
        elif kind == "text" and data.get("text", "").strip():
            await self.user_text(data["text"].strip())
        elif kind == "tool_result" and isinstance(call_id := data.get("id"), str):
            self.tool_result(call_id, data.get("result"))
        elif kind == "interrupt":
            await self.stop_turn()
        elif kind == "reset":
            await self.reset(voice=bool(data.get("voice", True)))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    if app.engine is None:
        await ws.close(code=1013, reason="Model not ready")
        return
    conv = Conversation(ws, app.engine)
    sender = asyncio.create_task(conv.sender())
    try:
        await conv.reset(voice=True)
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await conv.speech_audio(msg["bytes"])
                continue
            await conv.handle_message(json.loads(msg["text"]))
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("websocket error")
    finally:
        if conv.cancel is not None:
            conv.cancel.set()
        sender.cancel()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")  # noqa: S104 - the demo serves remote browsers
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--model", default=os.environ.get("MODEL_ID", "LiquidAI/LFM3-Audio-2B"))
    parser.add_argument(
        "--ssl-cert", default=None, help="PEM cert (browsers require HTTPS for mic off-localhost)"
    )
    parser.add_argument("--ssl-key", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    engine = Engine(args.model)
    app.engine = engine
    log.info("warming up")
    engine.submit(engine.warmup).result()
    log.info("ready")
    import uvicorn

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ssl_certfile=args.ssl_cert,
        ssl_keyfile=args.ssl_key,
        ws_max_size=8 * 1024 * 1024,
        log_level="info",
    )


if __name__ == "__main__":
    main()
