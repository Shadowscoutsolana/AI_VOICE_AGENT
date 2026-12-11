"""fake_exotel_call.py - test the /exotel route WITHOUT a phone or an Exotel account.

It plays Exotel's part the way its "Voicebot" step does:
  1. opens wss://<server>/exotel?key=...&language=..  (no webhook first)
  2. sends Exotel's "connected" + "start" messages (stream_sid, call_sid, from, to)
  3. streams "caller audio" in real time: 20 ms of 8 kHz 16-bit PCM per message
     - silence while Sneha greets, then (unless --greeting-only) a caller clip
  4. saves every audio message Sneha sends back -> .tmp/fake_exotel_agent.wav

    python phase5/fake_exotel_call.py --key <DEMO_KEY> [--greeting-only] [caller.wav]

Voice cost: the greeting is the saved file (free); a reply to the clip is ~₹0.15-0.25.
Also checks that a wrong key is refused.
"""

import argparse
import asyncio
import base64
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")

SERVER = "ws://127.0.0.1:8765"
CHUNK = 320                        # 20 ms at 8 kHz, 2 bytes per sample
SILENCE = b"\0" * CHUNK


def load_caller_audio(path: Path) -> bytes:
    """Any 16-bit mono WAV -> 8 kHz 16-bit PCM, like Exotel sends."""
    w = wave.open(str(path))
    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    step = w.getframerate() / 8000
    return pcm[(np.arange(int(len(pcm) / step)) * step).astype(int)].astype(np.int16).tobytes()


async def wrong_key_refused(server: str) -> bool:
    try:
        async with connect(f"{server}/exotel?key=wrong") as ws:
            await ws.send(json.dumps({"event": "connected"}))
            await ws.send(json.dumps({"event": "start", "stream_sid": "x", "start": {
                "stream_sid": "x", "call_sid": "y", "account_sid": "z"}}))
            await ws.recv()
    except Exception:                  # closed before / right after the handshake
        return True
    return False


async def main(server: str, key: str, language: str, clip_path: Path | None, stay: float = 0,
               key_in_start: bool = False):
    print(f"🔒 wrong key refused: {await wrong_key_refused(server)}")
    agent, events, seq = [], [], 0
    t0 = time.perf_counter()
    # Real Exotel may move "?key=..&language=.." into the start message's custom_parameters
    custom = {"key": key, "language": language} if key_in_start else {}
    url = f"{server}/exotel" + ("" if key_in_start else f"?key={key}&language={language}")
    async with connect(url) as ws:
        sid = "fake_stream_0001"
        await ws.send(json.dumps({"event": "connected"}))
        await ws.send(json.dumps({"event": "start", "sequence_number": 1, "stream_sid": sid,
                                  "start": {"stream_sid": sid, "call_sid": "fake_call_0001",
                                            "account_sid": "fake_account", "from": "09000000101",
                                            "to": "09513886363", "custom_parameters": custom,
                                            "media_format": {"encoding": "base64",
                                                             "sample_rate": "8000"}}}))
        print("1️⃣  WebSocket open, 'start' sent")

        async def receive():
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    if msg.get("event") == "media":
                        agent.append((time.perf_counter() - t0,
                                      base64.b64decode(msg["media"]["payload"])))
                    else:
                        events.append((round(time.perf_counter() - t0, 2), msg.get("event")))
            except ConnectionClosed:
                events.append((round(time.perf_counter() - t0, 2), "closed by server"))

        receiver = asyncio.create_task(receive())

        async def send(audio: bytes):
            nonlocal seq
            for i in range(0, len(audio), CHUNK):
                seq += 1
                piece = audio[i:i + CHUNK].ljust(CHUNK, b"\0")
                try:
                    await ws.send(json.dumps({"event": "media", "sequence_number": seq,
                                              "stream_sid": sid,
                                              "media": {"chunk": seq, "payload":
                                                        base64.b64encode(piece).decode()}}))
                except ConnectionClosed:
                    return
                await asyncio.sleep(0.02)

        while not agent or time.perf_counter() - t0 - agent[-1][0] < 1.2:
            await send(SILENCE * 5)
            if time.perf_counter() - t0 > 25:
                print("❌ no greeting audio within 25 s")
                break
        greeting_msgs = len(agent)
        if agent:
            print(f"2️⃣  greeting received: {sum(len(p) for _, p in agent) / 2 / 8000:.1f} s of "
                  f"audio (first at {agent[0][0]:.2f} s)")
        if clip_path:
            clip = load_caller_audio(clip_path)
            await send(clip)
            clip_end = time.perf_counter() - t0
            print(f"🗣  caller clip sent ({len(clip) / 16000:.1f} s), now silence...")
            while time.perf_counter() - t0 - clip_end < 12:
                await send(SILENCE * 5)
                if len(agent) > greeting_msgs and time.perf_counter() - t0 - agent[-1][0] > 1.5:
                    break
            reply = agent[greeting_msgs:]
            print(f"3️⃣  Sneha replied {reply[0][0] - clip_end:.2f} s after the clip ended"
                  if reply else "❌ no reply audio")
        if stay:                       # stay silent on the line: does the SERVER end the call?
            print(f"🤐 staying silent for up to {stay:.0f} s...")
            end = time.perf_counter() + stay
            while time.perf_counter() < end and not receiver.done():
                await send(SILENCE * 5)
            print(f"4️⃣  server closed the call: {receiver.done()} "
                  f"(at {time.perf_counter() - t0:.1f} s)")
        if not receiver.done():
            await ws.send(json.dumps({"event": "stop", "stream_sid": sid}))
        receiver.cancel()

    print(f"    other events from the server: {events[:10]}")
    out = ROOT / ".tmp" / "fake_exotel_agent.wav"
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
        w.writeframes(b"".join(p for _, p in agent))
    print(f"💾 what the 'phone' heard: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip", nargs="?", default=str(ROOT / ".tmp" / "caller_name.wav"))
    p.add_argument("--key", required=True)
    p.add_argument("--language", default="en")
    p.add_argument("--greeting-only", action="store_true")
    p.add_argument("--stay", type=float, default=0, help="then stay silent up to N s")
    p.add_argument("--key-in-start", action="store_true",
                   help="send key/language as custom_parameters, not in the URL")
    p.add_argument("--server", default=SERVER, help="ws://... or the wss://...trycloudflare.com address")
    a = p.parse_args()
    asyncio.run(main(a.server.rstrip("/"), a.key, a.language,
                     None if a.greeting_only else Path(a.clip), a.stay, a.key_in_start))
