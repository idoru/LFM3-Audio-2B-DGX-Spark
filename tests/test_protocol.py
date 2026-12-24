"""Verify the WebSocket contract using the same packets as the TypeScript tests."""

import asyncio
import json
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import numpy as np
from fastapi import WebSocket

from server.app import Conversation
from server.engine import Engine, Session
from server.tools import KNOWLEDGE_TOOL, SERVER_TOOLS

WIRE = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def immediate[R, **P](fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
    """Execute a fake GPU job synchronously but preserve its Future interface."""
    future: Future[R] = Future()
    future.set_result(fn(*args, **kwargs))
    return future


class ProtocolTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = Mock(spec=Engine)
        self.engine.submit.side_effect = immediate
        self.session = Session(cache=Mock(), length=128, voice=False)
        self.engine.new_session.return_value = self.session
        self.conv = Conversation(Mock(spec=WebSocket), self.engine)
        await self.conv.handle_message({"type": "reset", "voice": False})
        self.assertEqual(await self.receive(), WIRE["ready"])

    async def receive(self) -> dict[str, object] | bytes:
        return await asyncio.wait_for(self.conv.out.get(), 2)

    async def test_turn_order_and_reply_encoding(self) -> None:
        def generate(
            session: Session,
            cancel: threading.Event,
            on_text: Callable[[str], None],
            on_audio: Callable[[np.ndarray], None],
        ) -> dict:
            self.assertIs(session, self.session)
            self.assertFalse(cancel.is_set())
            on_text("Hello")
            on_audio(np.array([-1, 0, 1], dtype=np.float32))
            return {"text": "Hello", "tool_calls": [], "reason": "stop", "ttft_ms": 12, "ttfa_ms": None}

        self.engine.generate.side_effect = generate
        await self.conv.handle_message({"type": "text", "text": "  Hello  "})
        self.engine.add_user_text.assert_called_once_with(self.session, "Hello")
        self.assertEqual(await self.receive(), WIRE["turnStart"])
        self.assertEqual(await self.receive(), WIRE["text"])
        self.assertEqual(await self.receive(), bytes(WIRE["reply"]))
        self.assertEqual(await self.receive(), WIRE["turnEnd"])

    async def test_microphone_pcm_and_cancellation(self) -> None:
        packet = bytes(WIRE["microphone"])
        await self.conv.speech_audio(packet)
        self.engine.push_audio.assert_not_called()
        self.engine.push_audio.return_value = "hello"
        await self.conv.handle_message({"type": "speech_start"})
        await self.conv.speech_audio(packet)
        pcm = self.engine.push_audio.call_args.args[1]
        self.assertEqual(pcm.dtype, np.float32)
        np.testing.assert_array_equal(pcm, [-1, 0, 32767 / 32768])
        self.assertEqual(await self.receive(), {"type": "asr", "text": "hello", "final": False})
        await self.conv.handle_message({"type": "speech_cancel"})
        self.assertEqual(await self.receive(), {"type": "asr", "text": "", "final": True, "cancelled": True})
        await self.conv.handle_message({"type": "speech_end"})
        self.engine.generate.assert_not_called()

    async def test_server_tools_do_not_wait_for_browser(self) -> None:
        self.assertEqual(sorted(SERVER_TOOLS), WIRE["serverTools"])
        call = {"name": KNOWLEDGE_TOOL, "arguments": {}}
        result = await self.conv._call_tool(call, 1, threading.Event())
        event = await self.receive()
        if isinstance(event, bytes):
            self.fail("Expected a tool event")
        self.assertTrue(event["server"])
        self.assertEqual(result, event["result"])
        self.assertFalse(self.conv.tool_waiters)

    async def test_timed_out_browser_tool_releases_waiter(self) -> None:
        with patch("server.app.TOOL_TIMEOUT_S", 0):
            result = await self.conv._call_tool({"name": "list_todos", "arguments": {}}, 1, threading.Event())
        self.assertEqual(result, {"error": "list_todos timed out"})
        self.assertFalse(self.conv.tool_waiters)
