"""Drive the real web UI in headless Chromium with a WAV file as the microphone.

Exercises the whole browser path: AudioWorklet capture + resampling, VAD, WebSocket streaming, live captions,
browser-side tool execution, streamed 24 kHz playback. Saves screenshots to out/.

    PLAYWRIGHT_BROWSERS_PATH=.pw-browsers uv run --locked python scripts/browser_test.py out/fake_mic.wav
"""

import argparse
import asyncio
from pathlib import Path

from playwright.async_api import ConsoleMessage, async_playwright


def log_console(message: ConsoleMessage) -> None:
    if message.type in {"error", "warning"}:
        print(f"[console.{message.type}] {message.text}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mic_wav")
    ap.add_argument("--url", default="https://localhost:8766/")
    ap.add_argument("--seconds", type=float, default=80)
    args = ap.parse_args()
    mic_wav = await asyncio.to_thread(Path(args.mic_wav).resolve)
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={mic_wav}",
                "--autoplay-policy=no-user-gesture-required",
                "--ignore-certificate-errors",
            ]
        )
        page = await browser.new_page(viewport={"width": 1280, "height": 860}, ignore_https_errors=True)
        page.on("console", log_console)
        page.on("pageerror", lambda e: print(f"[pageerror] {e}"))
        await page.goto(args.url)
        await page.wait_for_selector("#conn.pill-on", timeout=30000)
        print("connected:", await page.text_content("#conn"))
        await page.click("#micBtn")
        shots = 0
        for t in range(int(args.seconds)):
            await asyncio.sleep(1)
            state = await page.text_content("#voiceState")
            if t % 5 == 0:
                print(f"t={t:3d}s orb={state!r}")
            if t in (12, 30, 60):
                shots += 1
                await page.screenshot(path=f"out/browser_{shots}.png")
        await page.screenshot(path="out/browser_final.png", full_page=True)
        msgs = await page.eval_on_selector_all(
            ".msg",
            "els => els.map(e => (e.classList.contains('user') ? 'USER: ' : 'ASSISTANT: ')"
            " + e.innerText.replace(/\\n+/g, ' | '))",
        )
        print("\n--- transcript ---")
        for m in msgs:
            print(m)
        print("\n--- side panels ---")
        print("timers:", await page.inner_text("#timers"))
        print("todos:", await page.inner_text("#todos"))
        print(
            "theme:",
            await page.evaluate("document.documentElement.dataset.theme"),
            "accent:",
            await page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--accent')"),
        )
        print("stats:", (await page.inner_text("#lastStats")).replace("\n", " "))
        await browser.close()


asyncio.run(main())
