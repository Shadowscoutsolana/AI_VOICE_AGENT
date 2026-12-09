"""
tts.py - Phase 1, Step 1.4: Text-to-Speech with Cartesia (batch mode)

Concept recap:
  TTS is STT in reverse:  text --HTTP POST--> Cartesia Sonic model --> audio samples
  We ask for RAW PCM (16-bit, mono) so the audio goes straight to the speaker
  with no conversion - the same format audio_io.play() already handles.

  The OUTPUT sample rate can differ from the mic's INPUT rate (16 kHz):
  24 kHz sounds nicer on speakers. Phone calls (Phase 5) will use 8 kHz.

Run from the project root:
    python phase1/tts.py                    # speak the greeting in the configured voice
    python phase1/tts.py --text "Hi there"  # speak your own text
    python phase1/tts.py --list             # show available English voices
    python phase1/tts.py --compare          # hear the greeting in several voices
    python phase1/tts.py --voice <VOICE_ID> # try a specific voice
"""

import os
import time
from dataclasses import dataclass

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

CARTESIA_URL = "https://api.cartesia.ai"
CARTESIA_VERSION = "2025-04-16"   # API version header - pinned so responses don't change shape
# Pinned model, not "sonic-latest": an upgrade should never change our agent's voice by surprise.
TTS_MODEL = os.getenv("TTS_MODEL", "sonic-3")
# Default: "Sneha - Empathetic Voice" - native Hindi female voice. Speaks natural
# Indian-accented English AND Hindi, so one voice covers both languages.
# She is FEMALE: Hindi replies must use feminine verb forms ("सकती हूँ", not "सकता हूँ").
TTS_VOICE_ID = os.getenv("TTS_VOICE_ID", "6b02ffe5-e3cb-48c0-a023-c72f85953375")
TTS_SAMPLE_RATE = int(os.getenv("TTS_SAMPLE_RATE", "24000"))
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en")


class TTSError(Exception):
    """Raised when speech synthesis fails, with a human-readable reason."""


@dataclass
class Speech:
    audio: np.ndarray    # int16 samples, ready for audio_io.play()
    sample_rate: int
    latency_ms: float    # request sent -> all audio received

    @property
    def seconds(self) -> float:
        return self.audio.size / self.sample_rate


_client: httpx.Client | None = None


def _get_client() -> httpx.Client:
    """One shared connection (keep-alive), like in stt.py."""
    global _client
    if _client is None:
        key = os.getenv("CARTESIA_API_KEY", "").strip()
        if not key:
            raise TTSError("CARTESIA_API_KEY is empty in .env")
        _client = httpx.Client(
            base_url=CARTESIA_URL,
            headers={"X-API-Key": key, "Cartesia-Version": CARTESIA_VERSION},
            timeout=httpx.Timeout(30.0, connect=5.0),
        )
    return _client


def warm_up() -> None:
    """Open the connection now with a free request (see stt.warm_up)."""
    try:
        _get_client().get("/voices", params={"limit": 1})
    except httpx.HTTPError:
        pass


def synthesize(text: str, voice_id: str = TTS_VOICE_ID,
               sample_rate: int = TTS_SAMPLE_RATE, language: str | None = None,
               speed: float | None = None) -> Speech:
    """Turn text into int16 audio samples. `language` overrides TTS_LANGUAGE ("en"/"hi").
    `speed` = speaking pace (1.0 = Cartesia default, range 0.6-1.5); None = default."""
    payload = {
        "model_id": TTS_MODEL,
        "transcript": text,
        "voice": {"mode": "id", "id": voice_id},
        "output_format": {
            "container": "raw",          # just the numbers, no WAV header
            "encoding": "pcm_s16le",     # signed 16-bit, little-endian = numpy int16
            "sample_rate": sample_rate,
        },
        "language": language or TTS_LANGUAGE,
    }
    if speed is not None:
        payload["generation_config"] = {"speed": speed}   # same setting the streaming agent uses

    t0 = time.perf_counter()
    try:
        r = _get_client().post("/tts/bytes", json=payload)
    except httpx.HTTPError as e:
        raise TTSError(f"could not reach Cartesia: {type(e).__name__}") from e
    latency_ms = (time.perf_counter() - t0) * 1000

    if r.status_code in (401, 403):
        raise TTSError(f"Cartesia rejected the API key ({r.status_code})")
    if r.status_code != 200:
        raise TTSError(f"Cartesia HTTP {r.status_code}: {r.text[:200]}")

    audio = np.frombuffer(r.content, dtype=np.int16)   # raw bytes -> numbers (reverse of STT)
    return Speech(audio=audio, sample_rate=sample_rate, latency_ms=latency_ms)


def list_voices(language: str = "en", limit: int = 100) -> list[dict]:
    """Return Cartesia's voices for one language (id, name, gender, description)."""
    r = _get_client().get("/voices", params={"limit": limit})
    if r.status_code != 200:
        raise TTSError(f"Cartesia HTTP {r.status_code}: {r.text[:200]}")
    return [v for v in r.json()["data"] if v.get("language") == language]


# Indian-accent voices for --compare. Most are native-Hindi voices speaking English,
# which gives natural Indian-English (and they can do Hindi/Hinglish later).
# All verified: Deepgram transcribed the greeting perfectly (confidence 1.00).
COMPARE_VOICES = {
    "1. Preeti - Steady Advisor (female)":          "92da9281-7cf3-4c61-be0f-face03a3312f",
    "2. Sneha - Empathetic Voice (female)":         "6b02ffe5-e3cb-48c0-a023-c72f85953375",
    "3. Diya - Service Specialist (female)":        "d2d3584d-1b44-428e-aab1-30255d28d978",
    "4. Kavita - Customer Care Agent (female)":     "56e35e2d-6eb6-4226-ab8b-9776515a7094",
    "5. Krishna - Friendly Pal (male, Indian English)": "c63361f8-d142-4c62-8da7-8f8149d973d6",
    "6. Amrit - Helpful Guide (male)":              "97303aad-1a66-4edf-870a-58e6ba545005",
    "7. Vikas - Approachable Voice (male)":         "adf97b9d-905c-41de-9fe9-afb387116d06",
}


def _self_test() -> None:
    import argparse

    from audio_io import play

    p = argparse.ArgumentParser(description="Speak text with Cartesia.")
    p.add_argument("--text", default="Hello! Thanks for calling. For verification, can I know your name?")
    p.add_argument("--voice", default=TTS_VOICE_ID, help="Cartesia voice ID")
    p.add_argument("--list", action="store_true", help="list English voices and exit")
    p.add_argument("--compare", action="store_true", help="play the text in several voices")
    args = p.parse_args()

    try:
        if args.list:
            for v in list_voices():
                print(f"{v['id']}  {v['name']:<40} {(v.get('gender') or ''):<10}")
            return

        voices = COMPARE_VOICES if args.compare else {"selected voice": args.voice}
        for label, vid in voices.items():
            print(f"🔊 {label}: \"{args.text}\"")
            s = synthesize(args.text, vid)
            print(f"   ⏱️ TTS {s.latency_ms:.0f} ms -> {s.seconds:.1f}s of audio "
                  f"({s.audio.size:,} samples @ {s.sample_rate} Hz)")
            play(s.audio, s.sample_rate)
            if args.compare:
                print(f"   voice id: {vid}\n")
                time.sleep(0.8)   # short gap so voices don't run into each other
    except TTSError as e:
        print(f"❌ {e}")


if __name__ == "__main__":
    _self_test()
