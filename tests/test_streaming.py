"""Exercise the streaming protocol without model weights, a microphone, or a GPU."""

import asyncio
import threading
import time
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

import torch
from fastapi import WebSocket

from server.app import Conversation
from server.engine import Engine, _AudioStream, parse_tool_calls, visible_text


class StreamingTests(TestCase):
    def test_partial_tool_markup_is_hidden(self) -> None:
        call = "<tool_call><function=set_timer><parameter=seconds>30</parameter></function></tool_call>"
        for i in range(1, len(call) + 1):
            self.assertEqual(visible_text("OK " + call[:i]), "OK ")
        self.assertEqual(visible_text("OK " + call + "done"), "OK done")
        self.assertEqual(parse_tool_calls(call), [{"name": "set_timer", "arguments": {"seconds": 30}}])

    def test_frame_batching_and_final_flush(self) -> None:
        engine = Mock(spec=Engine, device="cpu")
        codec = Mock()
        engine.codec = codec
        codec.decode.return_value.audio_values = [torch.empty(0)]
        stream = _AudioStream(engine, Mock(), time.perf_counter())
        with patch("server.engine.import_module") as module:
            module.return_value.LiquidCodecStreamingCache.return_value.finished = False
            for _ in range(7):
                stream.put(torch.zeros(3, dtype=torch.long))
            stream.decode(final=True)
        batches = [(call.args[0].shape[-1], call.kwargs["finalize"]) for call in codec.decode.call_args_list]
        self.assertEqual(batches, [(2, False), (4, False), (1, True)])
        self.assertEqual(stream.frame_count, 7)


class ConversationTests(IsolatedAsyncioTestCase):
    async def test_browser_tool_result_matches_request(self) -> None:
        conv = Conversation(Mock(spec=WebSocket), Mock(spec=Engine))
        call = {"name": "get_weather", "arguments": {"city": "Paris"}}
        pending = asyncio.create_task(conv._call_tool(call, 1, threading.Event()))
        message = await asyncio.wait_for(conv.out.get(), 2)
        if isinstance(message, bytes):
            self.fail("Expected a tool request")
        result = {"temperature": 14}
        await conv.handle_message({"type": "tool_result", "id": message["id"], "result": result})
        self.assertEqual(await asyncio.wait_for(pending, 2), result)
        self.assertFalse(conv.tool_waiters)

    async def test_interrupt_clears_pending_tool(self) -> None:
        conv = Conversation(Mock(spec=WebSocket), Mock(spec=Engine))
        conv.cancel = threading.Event()
        pending = asyncio.create_task(
            conv._call_tool({"name": "list_todos", "arguments": {}}, 2, conv.cancel)
        )
        await asyncio.wait_for(conv.out.get(), 2)
        await conv.handle_message({"type": "interrupt"})
        self.assertIsNone(await asyncio.wait_for(pending, 2))
        self.assertFalse(conv.tool_waiters)
