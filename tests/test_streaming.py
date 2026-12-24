"""Exercise the streaming protocol without model weights, a microphone, or a GPU."""

import threading
import time
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from transformers.generation.streamers import BaseStreamer

from server.engine import Engine, Session, _AudioStream, parse_tool_calls, visible_text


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

    def test_restored_voice_replaces_only_a_silent_first_sample(self) -> None:
        for voice, restored, first, retry in [
            (True, True, 11, True),  # ordinary text would lose voice
            (True, True, 12, False),  # native tool call
            (True, True, 13, False),  # interleaved
            (False, True, 11, False),
            (True, False, 11, False),
        ]:
            with self.subTest(voice=voice, restored=restored, first=first):
                engine = Mock(spec=Engine)
                engine.voice_starts = {12, 13}
                engine.im_end = 99
                engine.model = Mock()
                engine.tok = Mock()
                engine.tok.decode.return_value = "reply"
                engine._ids.return_value = torch.tensor([[42]])
                session = Session(cache=Mock(), voice=voice, restored=restored)
                deltas: list[str] = []

                def sample(*, streamer: BaseStreamer, token: int = first, **_kwargs: object) -> None:
                    streamer.put(torch.tensor([[42]]))
                    streamer.put(torch.tensor([[token]]))

                engine.model.generate.side_effect = sample
                Engine.generate(engine, session, threading.Event(), deltas.append, Mock())
                self.assertEqual(deltas, ["reply"])
                self.assertEqual(engine.model.generate.call_count, 2 if retry else 1)
                if retry:
                    engine._ids.assert_called_with("<|mixed_start|>")
