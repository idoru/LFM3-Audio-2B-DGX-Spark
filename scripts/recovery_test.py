"""Exercise real Chromium reload and agent death against a running private inference socket.

Run after npm run build. Uses a disposable database and only stops its own child gateway.
"""

import argparse
import asyncio
import re
import shutil
import tempfile
from pathlib import Path

from playwright.async_api import Page, async_playwright, expect


async def gateway(socket: str, directory: str, port: int) -> tuple[asyncio.subprocess.Process, int]:
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node 24+ is required")
    proc = await asyncio.create_subprocess_exec(
        node,
        "agent/server.ts",
        "--socket",
        socket,
        "--port",
        str(port),
        "--data",
        directory,
        stdout=asyncio.subprocess.PIPE,
    )
    if not proc.stdout:
        raise RuntimeError("Missing gateway output")
    line = await asyncio.wait_for(proc.stdout.readline(), 20)
    match = re.search(rb"port: (\d+)", line)
    if not match:
        raise RuntimeError(f"Gateway failed: {line!r}")
    return proc, int(match[1])


async def send(page: Page, text: str) -> None:
    await page.fill("#textIn", text)
    await page.press("#textIn", "Enter")


async def check(page: Page, socket: str, directory: str) -> None:
    proc, port = await gateway(socket, directory, 0)
    url = f"http://127.0.0.1:{port}"
    pcm: list[int] = []

    def frame(data: str | bytes) -> None:
        if isinstance(data, bytes):
            pcm.append(len(data) - 4)

    page.on("websocket", lambda ws: ws.on("framereceived", frame))
    try:
        ready = page.locator("#conn.pill-on")
        todos = page.locator("#todos li")
        replies = page.locator(".assistant .bubble")
        await page.goto(url)
        await ready.wait_for()
        await send(page, "Please add buy oat milk to my to-do list.")
        await expect(todos).to_contain_text(["oat milk"], timeout=30000)
        await page.locator(".assistant .meta").filter(has_text="TTFT").wait_for(timeout=60000)
        answer = await replies.last.inner_text()
        print("Before reload", answer)
        await page.check("#todos input")
        await expect(page.locator("#todos .done")).to_have_count(1)
        for _ in range(2):
            await page.reload()
            await ready.wait_for()
            await expect(replies).to_have_text([answer])
            await expect(todos).to_have_count(1)
            await expect(page.locator("#todos input")).to_be_checked()
        print("Two warm reloads retained a single completed item")
        await send(page, "Please start a 5 minute timer named Tea.")
        await expect(page.locator("#timers")).to_contain_text("Tea", timeout=30000)
        await page.locator(".tool .res").filter(has_text="timer_id").wait_for()
        # Kill the host without closing the harness. Its Python socket and GPU cache disappear too.
        proc.kill()
        await proc.wait()
        await page.locator("#conn.pill-err").wait_for()
        proc, _ = await gateway(socket, directory, port)
        await ready.wait_for()
        await expect(todos).to_have_count(1)
        await expect(page.locator("#todos input")).to_be_checked()
        await expect(page.locator("#timers .timer")).to_have_count(1)
        await expect(replies.first).to_have_text(answer)
        pcm.clear()
        await send(page, "What was the name of the timer I just asked you to set? Do not create another.")
        await page.locator(".assistant .meta").filter(has_text="TTFT").wait_for(timeout=60000)
        print("After cold recovery", await replies.last.inner_text(), sum(pcm), "PCM bytes")
        if sum(pcm) <= 0:
            raise RuntimeError("Spoken replies must resume after recovery")
        await expect(replies.last).to_contain_text(re.compile("tea", re.IGNORECASE))
        await expect(page.locator("#timers .timer")).to_have_count(1)
        await page.uncheck("#voiceOut")
        await expect(ready).to_have_text("ready · text-only")
        await page.reload()
        await expect(ready).to_have_text("ready · text-only")
        await expect(page.locator("#voiceOut")).not_to_be_checked()
        await expect(page.locator(".msg")).to_have_count(0)
        await expect(todos).to_have_count(1)
        other = await page.context.new_page()
        await other.goto(url)
        await other.locator("#conn.pill-on").wait_for()
        await expect(other.locator("#todos")).to_have_text("Nothing yet")
        await expect(other.locator("#timers")).to_have_text("No timers")
        print("Reset, voice mode and separate tab isolation passed")
    finally:
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()


async def run(socket: str) -> None:
    with tempfile.TemporaryDirectory() as directory:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            context = await browser.new_context()
            page = await context.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            await check(page, socket, directory)
            if errors:
                raise RuntimeError(str(errors))
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("socket")
    asyncio.run(run(str(Path(parser.parse_args().socket).resolve())))
