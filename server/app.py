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
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .engine import MAX_CONTEXT, Engine
from .tools import SERVER_TOOLS, TOOLS

log = logging.getLogger("lfm3.app")
WEB = Path(__file__).resolve().parent.parent / "web"
TOOL_TIMEOUT_S = 20

app = FastAPI()
engine: Engine | None = None


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/info")
async def info():
    return {"model": engine.model.name_or_path if engine else None, "dtype": "bfloat16", "tools": TOOLS}


app.mount("/static", StaticFiles(directory=WEB), name="static")


class Conversation:
    def __init__(self, ws: WebSocket, loop: asyncio.AbstractEventLoop):
        self.ws, self.loop = ws, loop
        self.out: asyncio.Queue = asyncio.Queue()
        self.session = None
        self.voice = True
        self.turn = 0
        self.turn_task: asyncio.Task | None = None
        self.cancel: threading.Event | None = None
        self.tool_waiters: dict[str, asyncio.Future] = {}
        self.speaking = False
        self.speech_t0 = 0.0
        self.pending_audio = []

    # ------------------------------------------------------------- output
    def emit(self, msg) -> None:
        """Thread-safe: queue a JSON dict or binary frame for the client."""
        self.loop.call_soon_threadsafe(self.out.put_nowait, msg)

    async def sender(self) -> None:
        while True:
            msg = await self.out.get()
            if isinstance(msg, (bytes, bytearray)):
                await self.ws.send_bytes(msg)
            else:
                await self.ws.send_text(json.dumps(msg))

    async def gpu(self, fn, *args):
        return await asyncio.wrap_future(engine.submit(fn, *args))

    # ------------------------------------------------------------- session
    async def reset(self, voice: bool = True) -> None:
        await self.stop_turn()
        self.voice = voice
        self.session = await self.gpu(engine.new_session, TOOLS, voice)
        self.emit({"type": "ready", "voice": voice, "tools": [t["name"] for t in TOOLS],
                   "context_tokens": self.session.length, "max_context": MAX_CONTEXT})

    async def stop_turn(self) -> None:
        if self.cancel is not None:
            self.cancel.set()
        for fut in list(self.tool_waiters.values()):
            if not fut.done():
                fut.cancel()
        self.tool_waiters.clear()
        if self.turn_task is not None and not self.turn_task.done():
            try:
                await self.turn_task
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - the turn reports its own errors
                pass
        self.turn_task = None

    async def ensure_room(self) -> None:
        if self.session.length > MAX_CONTEXT:
            self.emit({"type": "notice", "message": "Context full - starting a fresh conversation."})
            await self.reset(self.voice)

    # ------------------------------------------------------------- user input
    async def speech_start(self) -> None:
        await self.stop_turn()
        await self.ensure_room()
        self.speaking = True
        self.speech_t0 = time.perf_counter()
        await self.gpu(engine.begin_audio, self.session)

    async def speech_audio(self, data: bytes) -> None:
        if not self.speaking:
            return
        pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        # GPU jobs run in FIFO order; don't block the socket reader on them
        fut = engine.submit(engine.push_audio, self.session, pcm)
        fut.add_done_callback(self._asr_done)

    def _asr_done(self, fut) -> None:
        if fut.exception() is not None:
            log.exception("push_audio failed", exc_info=fut.exception())
            self.emit({"type": "error", "message": f"audio: {fut.exception()}"})
        elif fut.result():
            self.emit({"type": "asr", "text": fut.result(), "final": False})

    async def speech_end(self) -> None:
        if not self.speaking:
            return
        self.speaking = False
        t = time.perf_counter()
        tail = await self.gpu(engine.end_audio, self.session)
        self.emit({"type": "asr", "text": tail, "final": True,
                   "full": self.session.asr_text.strip(), "audio_s": round(self.session.audio_seconds, 2)})
        self.start_turn(finalize_ms=round((time.perf_counter() - t) * 1000))

    async def speech_cancel(self) -> None:
        if self.speaking:
            self.speaking = False
            await self.gpu(engine.cancel_audio, self.session)
            self.emit({"type": "asr", "text": "", "final": True, "cancelled": True})

    async def user_text(self, text: str) -> None:
        await self.stop_turn()
        await self.ensure_room()
        await self.gpu(engine.add_user_text, self.session, text)
        self.start_turn()

    # ------------------------------------------------------------- assistant turn
    def start_turn(self, **extra) -> None:
        self.cancel = threading.Event()
        self.turn_task = asyncio.create_task(self.run_turn(self.cancel, extra))

    async def run_turn(self, cancel: threading.Event, extra: dict) -> None:
        self.turn += 1
        turn = self.turn
        header = struct.pack("<I", turn)
        self.emit({"type": "turn_start", "turn": turn})

        def on_text(delta: str):
            self.emit({"type": "text", "turn": turn, "delta": delta})

        def on_audio(pcm: np.ndarray):
            self.emit(header + (pcm * 32767).astype("<i2").tobytes())

        try:
            for step in range(6):  # tool-call rounds
                result = await self.gpu(engine.generate, self.session, cancel, on_text, on_audio)
                stats = {k: v for k, v in result.items() if k not in ("text", "tool_calls")} | extra
                if not result["tool_calls"] or cancel.is_set():
                    self.emit({"type": "turn_end", "turn": turn, "reason": result["reason"],
                               "text": result["text"], "stats": stats})
                    return
                self.emit({"type": "tool_round", "turn": turn, "stats": stats})
                results = []
                for call in result["tool_calls"]:
                    call_id = uuid.uuid4().hex[:8]
                    if call["name"] in SERVER_TOOLS:
                        res = SERVER_TOOLS[call["name"]](call["arguments"])
                        self.emit({"type": "tool_call", "turn": turn, "id": call_id, "server": True, "result": res, **call})
                        results.append(res)
                        continue
                    fut = self.loop.create_future()
                    self.tool_waiters[call_id] = fut
                    self.emit({"type": "tool_call", "turn": turn, "id": call_id, **call})
                    try:
                        results.append(await asyncio.wait_for(fut, TOOL_TIMEOUT_S))
                    except asyncio.TimeoutError:
                        results.append({"error": f"{call['name']} timed out"})
                    except asyncio.CancelledError:
                        # stop_turn() cancelled the pending tool future (barge-in / reset)
                        if not cancel.is_set():
                            raise
                    finally:
                        self.tool_waiters.pop(call_id, None)
                    if cancel.is_set():
                        break
                if cancel.is_set():
                    self.emit({"type": "turn_end", "turn": turn, "reason": "interrupted", "text": "", "stats": {}})
                    return
                await self.gpu(engine.add_tool_results, self.session, results)
                pass  # keep finalize_ms on the final turn_end
            self.emit({"type": "turn_end", "turn": turn, "reason": "tool_loop_limit", "text": "", "stats": {}})
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("turn failed")
            self.emit({"type": "error", "message": f"generation failed: {e}"})
            self.emit({"type": "turn_end", "turn": turn, "reason": "error", "text": "", "stats": {}})

    def tool_result(self, call_id: str, result) -> None:
        fut = self.tool_waiters.get(call_id)
        if fut is not None and not fut.done():
            fut.set_result(result)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    conv = Conversation(ws, asyncio.get_running_loop())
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
            data = json.loads(msg["text"])
            kind = data.get("type")
            if kind == "speech_start":
                await conv.speech_start()
            elif kind == "speech_end":
                await conv.speech_end()
            elif kind == "speech_cancel":
                await conv.speech_cancel()
            elif kind == "text" and data.get("text", "").strip():
                await conv.user_text(data["text"].strip())
            elif kind == "tool_result":
                conv.tool_result(data.get("id"), data.get("result"))
            elif kind == "interrupt":
                await conv.stop_turn()
            elif kind == "reset":
                await conv.reset(voice=bool(data.get("voice", True)))
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        log.exception("websocket error")
    finally:
        if conv.cancel is not None:
            conv.cancel.set()
        sender.cancel()


def main():
    global engine
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--model", default=os.environ.get("MODEL_ID", "LiquidAI/LFM3-Audio-2B"))
    parser.add_argument("--ssl-cert", default=None, help="PEM cert (browsers require HTTPS for mic off-localhost)")
    parser.add_argument("--ssl-key", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    engine = Engine(args.model)
    log.info("warming up")
    engine.submit(engine.warmup).result()
    log.info("ready")
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, ssl_certfile=args.ssl_cert, ssl_keyfile=args.ssl_key,
                ws_max_size=8 * 1024 * 1024, log_level="info")


if __name__ == "__main__":
    main()
