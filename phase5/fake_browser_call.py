"""fake_browser_call.py - Phase 5.2: test the browser call path WITHOUT a browser.

Does what web/call.html does, in Python (aiortc - the same WebRTC library the server
uses): the same offer (audio first, then an unused video slot), POST /api/offer, then
audio both ways. The "microphone" is a WAV: 9 s of silence (the greeting plays), the
caller clip, then silence. Everything Sneha says is recorded to .tmp/fake_browser_agent.wav.

    python phase5/fake_browser_call.py [--server http://127.0.0.1:8765] [--key KEY]

Voice cost: the greeting is the saved file (free); one short reply (≈ ₹0.15).
"""

import argparse
import asyncio
import sys
import wave
from pathlib import Path

import httpx
import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer, MediaRecorder

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")


def make_mic_file(clip: Path, out: Path, before: float = 9.0, after: float = 8.0) -> float:
    w = wave.open(str(clip))
    rate, pcm = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = np.concatenate([np.zeros(int(rate * before), np.int16), pcm,
                            np.zeros(int(rate * after), np.int16)])
    with wave.open(str(out), "wb") as o:
        o.setnchannels(1); o.setsampwidth(2); o.setframerate(rate); o.writeframes(audio.tobytes())
    return len(audio) / rate


async def main(server: str, key: str, language: str):
    mic_file = ROOT / ".tmp" / "fake_browser_mic.wav"
    seconds = make_mic_file(ROOT / ".tmp" / "caller_name.wav", mic_file)
    out = ROOT / ".tmp" / "fake_browser_agent.wav"

    pc = RTCPeerConnection()
    player = MediaPlayer(str(mic_file))
    pc.addTransceiver(player.audio, direction="sendrecv")      # 1st: audio, like call.html
    pc.addTransceiver("video", direction="sendrecv")            # 2nd: unused video slot
    recorder = MediaRecorder(str(out))
    got_audio = asyncio.Event()

    @pc.on("track")
    def on_track(track):
        if track.kind == "audio":
            recorder.addTrack(track)
            got_audio.set()

    @pc.on("connectionstatechange")
    async def on_state():
        print(f"   connection: {pc.connectionState}", flush=True)

    await pc.setLocalDescription(await pc.createOffer())       # aiortc gathers ICE here
    r = httpx.post(f"{server}/api/offer", timeout=30, json={
        "sdp": pc.localDescription.sdp, "type": pc.localDescription.type,
        "request_data": {"language": language, "key": key}})
    print(f"1️⃣  POST /api/offer -> {r.status_code}")
    if r.status_code != 200:
        print(f"   {r.text}")
        await pc.close()
        return
    answer = r.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
    await asyncio.wait_for(got_audio.wait(), 15)
    await recorder.start()
    print(f"2️⃣  connected - talking for {seconds:.0f} s (silence, your name, silence)...")
    await asyncio.sleep(seconds + 1)
    await recorder.stop()
    await pc.close()

    # What came back: find the greeting and the reply in the recording
    w = wave.open(str(out))
    rate, ch = w.getframerate(), w.getnchannels()
    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)[::ch].astype(float)
    frame = int(rate * 0.05)
    loud = [np.sqrt((pcm[i:i + frame] ** 2).mean()) > 300 for i in range(0, len(pcm) - frame, frame)]
    spans, start = [], None
    for i, v in enumerate(loud + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            if not spans or i * 0.05 - spans[-1][1] > 1.0:
                spans.append([start * 0.05, i * 0.05])
            else:
                spans[-1][1] = i * 0.05
            start = None
    print(f"3️⃣  Sneha's speech in the recording (s): {[[round(a, 1), round(b, 1)] for a, b in spans]}")
    print("   expected: the greeting from ~0 s, then a reply after the caller clip (~9-10.6 s)")
    print(f"💾 {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://127.0.0.1:8765")
    p.add_argument("--key", default="")
    p.add_argument("--language", default="en")
    a = p.parse_args()
    asyncio.run(main(a.server.rstrip("/"), a.key, a.language))
