"""
stt.py - Phase 1, Step 1.2: Speech-to-Text with Deepgram (batch / pre-recorded mode)

Concept recap:
  audio samples (int16 numbers) --HTTP POST--> Deepgram Nova model --> JSON with transcript

We send RAW PCM (just the numbers, no WAV header), so we must describe the
format in the URL:  encoding=linear16 (16-bit PCM), sample_rate, channels.
This is the same way streaming (Phase 2) and phone audio (Phase 5) work.

Run from the project root:
    python phase1/stt.py                 # record from mic, then transcribe
    python phase1/stt.py --seconds 10    # longer recording
    python phase1/stt.py --file recordings/test_recording_16000.wav
"""

import os
import time
from dataclasses import dataclass

import httpx
import numpy as np
from dotenv import load_dotenv

from audio_io import CHANNELS, SAMPLE_RATE

load_dotenv()

DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"
STT_MODEL = os.getenv("STT_MODEL", "nova-3")
# "en" = English. "multi" = multilingual (e.g. English + Hindi code-switching).
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "en")


class STTError(Exception):
    """Raised when transcription fails, with a human-readable reason."""


@dataclass
class Transcript:
    text: str            # what was said ("" if nothing recognized)
    confidence: float    # 0.0 - 1.0, how sure the model is
    latency_ms: float    # time from sending the request to getting the answer
    audio_seconds: float # how much audio we sent


# One shared HTTP client = connection reuse ("keep-alive").
# The first request pays for the TCP + TLS handshake (~100-300 ms);
# later requests reuse the open connection and skip that cost.
_client: httpx.Client | None = None


def _get_client() -> httpx.Client:
    global _client
    if _client is None:
        key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        if not key:
            raise STTError("DEEPGRAM_API_KEY is empty in .env")
        _client = httpx.Client(
            headers={"Authorization": f"Token {key}"},
            timeout=httpx.Timeout(30.0, connect=5.0),
        )
    return _client


def warm_up() -> None:
    """
    Open the connection now (TCP + TLS handshake) so the caller's first sentence
    doesn't pay ~1 s of setup. Call it when the call starts.

    Measured: a simple GET only removed part of the cold cost - Deepgram's first
    *transcription* was still slow. So we warm up the exact same path: transcribe
    0.25 s of silence (costs a tiny fraction of a cent).
    """
    try:
        transcribe(np.zeros(SAMPLE_RATE // 4, dtype=np.int16))
    except STTError:
        pass   # warm-up is best-effort; the real request will report real errors


def transcribe(audio: np.ndarray, sample_rate: int = SAMPLE_RATE,
               language: str | None = None) -> Transcript:
    """Send int16 mono samples to Deepgram and return the transcript.
    `language` overrides STT_LANGUAGE (e.g. "multi" for Hindi/Hinglish calls)."""
    params = {
        "model": STT_MODEL,
        "language": language or STT_LANGUAGE,
        "smart_format": "true",        # punctuation + numbers ("one two three" -> "123")
        "encoding": "linear16",        # raw 16-bit PCM ...
        "sample_rate": str(sample_rate),  # ... at this rate ...
        "channels": str(CHANNELS),     # ... mono
    }
    body = audio.astype(np.int16).tobytes()   # numbers -> raw bytes (2 bytes per sample)

    t0 = time.perf_counter()
    try:
        r = _get_client().post(DEEPGRAM_URL, params=params, content=body,
                               headers={"Content-Type": "audio/raw"})
    except httpx.HTTPError as e:
        raise STTError(f"could not reach Deepgram: {type(e).__name__}") from e
    latency_ms = (time.perf_counter() - t0) * 1000

    if r.status_code in (401, 403):
        raise STTError(f"Deepgram rejected the API key ({r.status_code})")
    if r.status_code != 200:
        raise STTError(f"Deepgram HTTP {r.status_code}: {r.text[:200]}")

    # The answer is nested: results -> channels[0] -> alternatives[0] (the best guess)
    best = r.json()["results"]["channels"][0]["alternatives"][0]
    return Transcript(
        text=best["transcript"].strip(),
        confidence=float(best["confidence"]),
        latency_ms=latency_ms,
        audio_seconds=audio.size / sample_rate,
    )


def _self_test() -> None:
    import argparse
    from pathlib import Path

    from audio_io import RECORDINGS_DIR, load_wav, record, save_wav

    parser = argparse.ArgumentParser(description="Record (or load) audio and transcribe it.")
    parser.add_argument("--seconds", type=float, default=7.0, help="recording length")
    parser.add_argument("--file", type=Path, help="transcribe this .wav instead of recording")
    args = parser.parse_args()

    if args.file:
        audio, rate = load_wav(args.file)
        print(f"📂 Loaded {args.file} ({audio.size / rate:.1f}s @ {rate} Hz)")
    else:
        rate = SAMPLE_RATE
        input("Press Enter, then speak...")
        print(f"🎤 Speak now! ({args.seconds:.0f} seconds)")
        audio = record(args.seconds, rate)
        saved = save_wav(audio, RECORDINGS_DIR / "last_stt_test.wav", rate)
        print(f"⏹️  Recording finished (saved to {saved.name})")

    print(f"📤 Sending to Deepgram (model={STT_MODEL}, language={STT_LANGUAGE})...")
    try:
        t = transcribe(audio, rate)
    except STTError as e:
        print(f"❌ {e}")
        return

    print(f'\n📝 You said : "{t.text}"' if t.text else "\n📝 (no speech recognized)")
    print(f"🎯 Confidence: {t.confidence:.2f}")
    print(f"⏱️  STT latency: {t.latency_ms:.0f} ms for {t.audio_seconds:.1f}s of audio")


if __name__ == "__main__":
    _self_test()
