"""Hosted-runner integration tests. Replace GPU computation only, keeping both real servers."""

import asyncio
import json
import re
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

import numpy as np
import soundfile as sf
import uvicorn

from scripts import recovery_test
from server.app import app
from server.engine import Engine, Session


class ScriptedEngine(Engine):
    """Use the real FIFO, chat formatting and restore path with a tiny text cache."""

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1)

    def new_session(self, tools: list[dict], *, voice: bool = True) -> Session:
        return Session(cache=Mock(), voice=voice, length=len(tools), stats={"history": ""})

    def _feed_text(self, s: Session, text: str) -> None:
        s.stats["history"] += text

    def begin_audio(self, s: Session) -> None:
        s.in_audio = True
        s.asr_text = ""

    def push_audio(self, s: Session, pcm16k: np.ndarray, *, is_final: bool = False) -> str:
        if is_final:
            if not s.asr_text:
                raise RuntimeError("No microphone packets reached inference")
            s.in_audio = False
            self.add_user_text(s, s.asr_text)
        elif pcm16k.size and not s.asr_text:
            s.asr_text = "Set a timer for Tea."
            return s.asr_text
        return ""

    @staticmethod
    def restored_timer(s: Session) -> str:
        history = s.stats["history"]
        if not s.restored or "<function=set_timer>" not in history:
            raise RuntimeError("Timer call missing from the restored cache")
        for body in re.findall(r"<tool_response>\n(.*?)\n</tool_response>", history, re.DOTALL):
            for line in body.splitlines():
                result = json.loads(line)
                if "timer_id" in result:
                    return result["label"]
        raise RuntimeError("Timer result missing from the restored cache")

    def generate(
        self,
        s: Session,
        cancel: threading.Event,
        on_text: Callable[[str], None],
        on_audio: Callable[[np.ndarray], None],
        max_new_tokens: int = 1500,
    ) -> dict:
        if max_new_tokens <= 0:
            raise ValueError("Expected a positive token budget")
        history: str = s.stats["history"]
        last = history.rsplit("<|im_start|>", 1)[-1]
        calls = []
        text = ""
        if last.startswith("tool"):
            if '"ok": true' not in last:
                raise RuntimeError(f"Missing tool result: {last}")
            # Keep the recovery probe in flight until it kills the gateway.
            if "5 minute timer named Tea" in history and not cancel.wait(15):
                raise RuntimeError("Gateway never disconnected")
            text = "Done."
        elif "name of the timer" in last:
            # Require the previous call and its result, not just the user's timer prompt.
            text = self.restored_timer(s)
        elif "timer" in last:
            calls.append({"name": "set_timer", "arguments": {"seconds": 300, "label": "Tea"}})
        elif "story" in last:
            on_text("Once upon a time")
            if not cancel.wait(10):
                raise RuntimeError("Barge-in never cancelled the GPU worker")
        else:
            item = "buy oat milk" if "oat milk" in last else "pack an umbrella"
            calls.append({"name": "add_todo", "arguments": {"item": item}})
        if text:
            on_text(text)
            if s.voice:
                on_audio(np.zeros(2400, dtype=np.float32))
        return {
            "text": text,
            "tool_calls": calls,
            "context_tokens": s.length,
            "reason": "interrupted" if cancel.is_set() else "stop",
            "ttft_ms": 1,
            "ttfa_ms": 2 if text and s.voice else None,
        }


class StackTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.socket = str(Path(self.directory) / "model.sock")
        engine = ScriptedEngine()
        self.addCleanup(engine.executor.shutdown)
        app.state.engine = engine
        server = uvicorn.Server(uvicorn.Config(app, uds=self.socket, log_level="warning"))
        task = asyncio.create_task(server.serve())

        async def stop() -> None:
            server.should_exit = True
            await asyncio.wait_for(task, 10)

        self.addAsyncCleanup(stop)
        async with asyncio.timeout(15):
            while not server.started:
                if task.done():
                    await task
                    self.fail("Inference server stopped during startup")
                await asyncio.sleep(0.05)

    async def test_reload_crash_and_cold_recovery(self) -> None:
        await recovery_test.run(self.socket)

    async def test_browser_microphone_and_websocket_barge_in(self) -> None:
        proc, port = await recovery_test.gateway(self.socket, self.directory, 0)
        try:
            out = Path(self.directory) / "out"
            await asyncio.to_thread(out.mkdir)
            wav = out / "silence.wav"
            await asyncio.to_thread(sf.write, wav, np.zeros(8000, dtype=np.float32), 16000)
            browser = await self.client("browser_test.py", "--url", f"http://127.0.0.1:{port}/")
            self.assertIn("set_timer", browser)
            self.assertIn("Set a timer for Tea.", browser)
            ws = await self.client("ws_client_test.py", "--url", f"ws://127.0.0.1:{port}/ws", str(wav))
            self.assertEqual(ws.count("agent tool set_timer"), 2)
            self.assertEqual(ws.count("agent tool add_todo"), 1)
        finally:
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()

    async def client(self, script: str, *args: str) -> str:
        path = Path(__file__).parents[1] / "scripts" / script
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(path), *args, cwd=self.directory, stdout=asyncio.subprocess.PIPE
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), 90)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        self.assertEqual(proc.returncode, 0, stdout.decode())
        return stdout.decode()
