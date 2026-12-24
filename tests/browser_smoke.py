"""Run the built application in Chromium against a deterministic WebSocket peer."""

import asyncio
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest import IsolatedAsyncioTestCase

from playwright.async_api import WebSocketRoute, async_playwright, expect

WEB = Path(__file__).resolve().parents[1] / "web"
WIRE = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


class Assets(SimpleHTTPRequestHandler):
    # AudioWorklet requests bypass Playwright page routes. Serve the real build over HTTP.
    def translate_path(self, path: str) -> str:
        return super().translate_path(path.removeprefix("/static"))


class BrowserTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), partial(Assets, directory=str(WEB))))
        self.origin = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    async def test_chat_tool_and_microphone(self) -> None:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]
            )
            page = await browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            incoming: asyncio.Queue[str | bytes] = asyncio.Queue()
            connected = asyncio.get_running_loop().create_future()

            def attach(socket: WebSocketRoute) -> None:
                socket.on_message(incoming.put_nowait)
                connected.set_result(socket)

            await page.route_web_socket("**/ws", attach)
            await page.goto(self.origin)
            socket: WebSocketRoute = await asyncio.wait_for(connected, 5)
            self.assertEqual(json.loads(await asyncio.wait_for(incoming.get(), 5))["type"], "zone")
            socket.send(json.dumps(WIRE["ready"]))
            await expect(page.locator("#conn")).to_have_text("ready · text-only")
            await page.fill("#textIn", "Hello")
            await page.press("#textIn", "Enter")
            self.assertEqual(
                json.loads(await asyncio.wait_for(incoming.get(), 5)), {"type": "text", "text": "Hello"}
            )
            socket.send(json.dumps(WIRE["turnStart"]))
            socket.send(
                json.dumps(
                    {
                        "type": "tool_call",
                        "turn": 1,
                        "name": "add_todo",
                        "id": "todo1",
                        "arguments": {"item": "Check mic"},
                    }
                )
            )
            socket.send(json.dumps({"type": "tool_result", "id": "todo1", "text": "added"}))
            await expect(page.locator(".tool .res")).to_have_text("→ added")
            state = {
                "mode": "light",
                "volume": 45,
                "accent": "teal",
                "todos": [{"text": "Check mic", "done": False}],
                "timers": [],
            }
            socket.send(json.dumps({"type": "controls", "state": state}))
            await expect(page.locator("#volume")).to_have_value("45")
            await expect(page.locator("#voiceOut")).not_to_be_checked()
            await expect(page.locator("#todos")).to_have_text("Check mic")
            socket.send(json.dumps(WIRE["text"]))
            socket.send(json.dumps(WIRE["turnEnd"]))
            await expect(page.locator(".assistant .bubble")).to_have_text("Hello")
            history = {
                "type": "history",
                "items": [{"role": "user", "text": "Hi"}, {"role": "assistant", "text": "Recovered"}],
            }
            for _ in range(2):
                socket.send(json.dumps(history))
            await expect(page.locator(".assistant .bubble")).to_have_text("Recovered")
            await expect(page.locator(".user .bubble")).to_have_text("Hi")
            await page.check('input[value="ptt"]')
            await page.click("#micBtn")
            await expect(page.locator("#micBtn")).to_have_text("Stop mic")
            await page.keyboard.down("Space")
            self.assertEqual(json.loads(await asyncio.wait_for(incoming.get(), 5)), {"type": "speech_start"})
            packet = await asyncio.wait_for(incoming.get(), 5)
            self.assertIsInstance(packet, bytes)
            self.assertEqual(len(packet), 3200)
            await page.keyboard.up("Space")
            await page.click("#micBtn")
            await expect(page.locator("#micBtn")).to_have_text("Start mic")
            self.assertEqual(errors, [])
            await browser.close()
