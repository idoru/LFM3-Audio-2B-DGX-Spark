"""Contract between Pi and the disposable Python inference cache."""

import asyncio
import json
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock

import numpy as np
from fastapi import WebSocket

from server.app import Inference
from server.engine import Engine, Session
from server.tools import TOOLS

WIRE = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def immediate[R, **P](fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
    future: Future[R] = Future()
    future.set_result(fn(*args, **kwargs))
    return future


class RestoreTests(TestCase):
    def test_replay_only_prefills_active_history_in_order(self) -> None:
        engine = Mock(spec=Engine)
        session = Session(cache=Mock())
        Engine.restore(
            engine,
            session,
            [
                {"role": "user", "text": "Tea?"},
                {"role": "assistant", "text": "<tool_call>timer</tool_call>"},
                {"role": "tool", "text": '{"ok":true}'},
                {"role": "assistant", "text": "Done"},
            ],
        )
        engine._feed_text.assert_called_once_with(
            session,
            "<|im_start|>user\nTea?<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>timer</tool_call><|im_end|>\n"
            '<|im_start|>tool\n<tool_response>\n{"ok":true}\n</tool_response><|im_end|>\n'
            "<|im_start|>assistant\nDone<|im_end|>\n",
        )
        engine.generate.assert_not_called()
        with self.assertRaises(ValueError):
            Engine.restore(engine, session, [{"role": "system", "text": "unexpected"}])


class ProtocolTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = Mock(spec=Engine)
        self.engine.submit.side_effect = immediate
        self.session = Session(cache=Mock(), length=128, voice=False)
        self.engine.new_session.return_value = self.session
        self.conv = Inference(Mock(spec=WebSocket), self.engine)
        await self.conv.handle_message({"type": "reset", "voice": False, "tools": TOOLS, "history": []})
        self.assertEqual(await self.receive(), WIRE["ready"])

    async def receive(self) -> dict[str, object] | bytes:
        return await asyncio.wait_for(self.conv.out.get(), 2)

    async def test_one_generation_never_dispatches_a_tool(self) -> None:
        calls = [{"name": "list_todos", "arguments": {}}]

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
            return {"text": "Hello", "tool_calls": calls, "reason": "stop"}

        self.engine.generate.side_effect = generate
        await self.conv.handle_message({"type": "generate", "turn": 1, "text": "Hello"})
        self.assertEqual(await self.receive(), WIRE["text"])
        self.engine.add_user_text.assert_called_once_with(self.session, "Hello")
        self.assertEqual(await self.receive(), bytes(WIRE["reply"]))
        self.assertEqual(
            await self.receive(),
            {"type": "generated", "text": "Hello", "tool_calls": calls, "reason": "stop"},
        )
        self.engine.generate.assert_called_once()
        self.engine.add_tool_results.assert_not_called()
        await self.conv.handle_message({"type": "generate", "turn": 1, "results": [{"items": []}]})
        await self.receive()
        self.engine.add_tool_results.assert_called_once_with(self.session, [{"items": []}])
        self.engine.add_user_text.assert_called_once()
        await self.conv.handle_message({"type": "interrupt"})
        self.assertTrue(self.conv.cancel.is_set())

    async def test_mic_finalization_never_generates_or_adds_asr_to_cache(self) -> None:
        packet = bytes(WIRE["microphone"])
        self.conv.speech_audio(packet)
        self.engine.push_audio.assert_not_called()
        self.engine.push_audio.return_value = "hello"
        await self.conv.handle_message({"type": "speech_start"})
        self.session.in_audio = True
        self.conv.speech_audio(packet)
        pcm = self.engine.push_audio.call_args.args[1]
        self.assertEqual(pcm.dtype, np.float32)
        np.testing.assert_array_equal(pcm, [-1, 0, 32767 / 32768])
        self.assertEqual(await self.receive(), {"type": "asr", "text": "hello", "final": False})
        self.session.asr_text = "hello there"
        self.engine.end_audio.return_value = " there"
        await self.conv.handle_message({"type": "speech_end"})
        event = await self.receive()
        if isinstance(event, bytes):
            self.fail("Expected ASR")
        self.assertEqual(event["full"], "hello there")
        self.engine.generate.assert_not_called()
        self.engine.add_user_text.assert_not_called()

    async def test_reset_replaces_the_entire_cache(self) -> None:
        replacement = Session(cache=Mock(), length=178)
        self.engine.new_session.return_value = replacement
        history = [{"role": "user", "text": "tea"}]
        await self.conv.handle_message({"type": "reset", "voice": True, "tools": TOOLS, "history": history})
        self.assertIs(self.conv.session, replacement)
        self.engine.restore.assert_called_with(replacement, history)
