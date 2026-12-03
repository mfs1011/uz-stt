"""Stream an audio file to /ws/stream at real-time pace, like a microphone would, and print what comes back.

usage: live_client.py <audio> [ws://127.0.0.1:8080/ws/stream?lang=uz-Latn] [speed]
Needs ffmpeg and `pip install websockets`.
"""

import asyncio
import json
import subprocess
import sys
import time

import websockets

CHUNK = 1600  # 100 ms at 16 kHz, what the browser page sends


async def main():
    path = sys.argv[1]
    url = sys.argv[2] if len(sys.argv) > 2 else "ws://127.0.0.1:8080/ws/stream?lang=uz-Latn"
    speed = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    samples = len(pcm) // 4
    async with websockets.connect(url, max_size=None) as ws:
        t0 = time.perf_counter()
        first = None
        final = []

        async def send():
            for i in range(0, samples, CHUNK):
                await ws.send(pcm[i * 4 : (i + CHUNK) * 4])
                await asyncio.sleep(CHUNK / 16000 / speed)
            await ws.send("stop")
            return time.perf_counter()

        sender = asyncio.create_task(send())
        async for raw in ws:
            m = json.loads(raw)
            now = time.perf_counter() - t0
            audio_pos = min(now * speed, samples / 16000)
            if m["type"] == "partial":
                if first is None and (m["open"] or m["tail"]):
                    first = now
                print(f"{now:6.2f}s (audio {audio_pos:5.1f}s)  ~ {m['open']} | {m['tail']}")
            elif m["type"] == "commit":
                final.append(m["text"])
                print(f"{now:6.2f}s (audio {audio_pos:5.1f}s)  ✓ {m['text']}")
            elif m["type"] == "done":
                end = await sender
                print(f"\nfirst text after {first:.2f}s; final text {time.perf_counter() - end:.2f}s after the audio ended")
                print("FINAL:", " ".join(final))
                break
            else:
                print(m)


asyncio.run(main())
