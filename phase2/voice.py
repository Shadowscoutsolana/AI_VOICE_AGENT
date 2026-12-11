"""
voice.py - Phase 2: Sneha's voice, switchable between providers, with a credit meter

Three jobs, all about the TTS (text -> speech) part of the pipeline:

1. PROVIDER SWITCH - TTS_PROVIDER in .env picks the voice service:
       sarvam   -> Sarvam AI "Bulbul v3" (Indian company; English + Hindi)   [default]
       cartesia -> Cartesia "Sonic 3" (what we used until the free credits ran out)
   The rest of the agent never names a provider - same idea as LLM_PROVIDER.

2. CREDIT METER - voice services bill per CHARACTER spoken. Every piece of text
   sent to the TTS passes through count() (a Pipecat "text transform"), so we
   know exactly what each call cost. The running total lives in
   recordings/tts_usage.json, and the call summary prints e.g.
       🔊 this call: 1,140 chars ≈ ₹3.42 | sarvam total: 9,870 chars ≈ ₹29.61 of ₹100

3. PRE-RECORDED FIXED PHRASES - the greeting (and "are you still there?") are the
   same on every call, so paying to synthesize them every time is waste.
   phrase_audio() makes each ONCE, saves it to
   recordings/cache/, and every later call plays the file for free. The cache
   file name includes provider + voice + speed + text, so changing any of them
   makes a fresh recording automatically.
"""

import base64
import hashlib
import io
import json
import os
import re
import sys
import wave
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase1"))
from call_ender import strip_end_call  # noqa: E402

USAGE_FILE = ROOT / "recordings" / "tts_usage.json"
CACHE_DIR = ROOT / "recordings" / "cache"
SAMPLE_RATE = 24000   # both providers default to 24 kHz

PROVIDER = os.getenv("TTS_PROVIDER", "sarvam").strip().lower()

# Sarvam settings (step 2 picks the voice by ear)
SARVAM_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
SARVAM_SPEAKER = os.getenv("SARVAM_SPEAKER", "ritu")   # picked by ear 2026-12-10
SARVAM_PACE = float(os.getenv("SARVAM_PACE", "1.0"))      # 0.5 - 2.0
# Price per 10,000 characters, and the budget we must stay inside (₹).
PRICE_PER_10K = {"sarvam": float(os.getenv("SARVAM_PRICE_PER_10K", "30")),
                 "cartesia": float(os.getenv("CARTESIA_PRICE_PER_10K", "0"))}
BUDGET = {"sarvam": float(os.getenv("SARVAM_BUDGET", "100"))}

# Cartesia settings (unchanged from before)
CARTESIA_VOICE = os.getenv("TTS_VOICE_ID", "6b02ffe5-e3cb-48c0-a023-c72f85953375")  # Sneha
CARTESIA_SPEED = float(os.getenv("TTS_SPEED", "0.9"))


# ---------------------------------------------------------------- credit meter
class CreditMeter:
    """Counts characters sent to the voice service (= what we're billed for)."""

    def __init__(self, provider: str = PROVIDER):
        self.provider = provider
        self.call_chars = 0

    async def count(self, text: str, _text_type) -> str:
        """Pipecat text transform: sees every piece of text right before it's spoken."""
        self.call_chars += len(text.strip())
        return text   # unchanged - we only look

    def cost(self, chars: int) -> float:
        return chars / 10_000 * PRICE_PER_10K.get(self.provider, 0)

    def save_and_report(self) -> str:
        """Add this call to the running total on disk; return the summary line."""
        totals = {}
        try:
            totals = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        total = totals.get(self.provider, 0) + self.call_chars
        totals[self.provider] = total
        USAGE_FILE.parent.mkdir(exist_ok=True)
        USAGE_FILE.write_text(json.dumps(totals, indent=2), encoding="utf-8")

        line = (f"🔊 this call: {self.call_chars:,} chars ≈ ₹{self.cost(self.call_chars):.2f}"
                f" | {self.provider} total: {total:,} chars ≈ ₹{self.cost(total):.2f}")
        if self.provider in BUDGET:
            line += f" of ₹{BUDGET[self.provider]:.0f}"
        return line


def add_to_total(provider: str, chars: int) -> None:
    """For spending outside a call (e.g. making the greeting file once)."""
    m = CreditMeter(provider)
    m.call_chars = chars
    m.save_and_report()


# ---------------------------------------------------------------- TTS service
def fix_pronunciation(text: str, fixes: dict[str, str]) -> str:
    """Swap whole words the voice says badly for a spelling it says well.
    {"clothing": "clothes"}: "Clothing for kids" -> "clothes for kids". Case-insensitive."""
    if not fixes:
        return text
    lookup = {k.lower(): v for k, v in fixes.items()}
    words = sorted(lookup, key=len, reverse=True)          # longest first: "home decor" before "decor"
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)
    return pattern.sub(lambda m: lookup[m.group(0).lower()], text)


_NUMBER_NAMES = {
    "en": "zero one two three four five six seven eight nine ten eleven twelve".split(),
    "hi": "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह".split(),
}
_DIGIT_WORD = {"en": "digit", "hi": "डिजिट"}
_N_DIGIT = re.compile(r"\b(\d{1,2})\s*-?\s*digits?\b", re.IGNORECASE)
_HYPHENED_DIGITS = re.compile(r"\b\d(?:\s*[-–]\s*\d){2,}\b")     # 5-4-2-2-6-1
# "ticket number is 54, 27, 44": groups of digits right after "number"/"ticket"
_CUED_ID = re.compile(r"\b(number|ticket|नंबर|टिकट)(\D{0,12}?)"
                      r"(\d{2,}(?:(?:,\s*|\s+|\s*[-–]\s*)\d{2,4})*)", re.IGNORECASE)
# a bare 5+ digit number that is not money: "order 41283095", "ticket 542744"
_LONG_ID = re.compile(r"(?<![₹\d.,])(?<!Rs )(?<!Rs\. )\b\d{5,}\b"
                      r"(?!\s*(?:rupees|rs\b|रुपये|रुपए))", re.IGNORECASE)
MIN_ID_DIGITS = 5          # shorter numbers are quantities, sizes, days...
# Phase 6: the end of a phone number - "the number ending 3210", "last four digits 0101"
# ("अंत में 3210" = "ending 3210" - Phase 6 eval, Hindi hand-off)
_ENDING_DIGITS = re.compile(r"(ending(?:\s+(?:in|with))?|last\s+(?:four|4)\s+digits?"
                            r"(?:\s+(?:are|is))?|आख़?िरी\s+(?:चार|4)\s+अंक|अंत\s+में)"
                            r"(\s*:?\s*)(\d{3,4})\b",
                            re.IGNORECASE)


def _one_by_one(digits: str) -> str:
    return " ".join(re.findall(r"\d", digits))


_SPLIT_CONTRACTION = re.compile(r"(\w) ['’](t|s|re|ll|ve|m|d)\b")


def tidy_text(text: str) -> str:
    """Gemini glitch seen in the 4.4 eval: "I can 't change" -> "I can't change"."""
    return _SPLIT_CONTRACTION.sub(r"\1'\2", text)


def speak_numbers(text: str, language: str = "en") -> str:
    """Write numbers the way the voice should SAY them (found in the 4.3 live calls):
      "8-digit order number"         -> "eight digit order number"   (Sarvam spelled out "digit")
      "ticket 5-4-2-2-6-1"           -> "ticket 5 4 2 2 6 1"          (no hyphens to read out)
      "ticket number is 54, 27, 44"  -> "... is 5 4 2 7 4 4"  (she said "fifty-four, twenty-
                                        seven..." and the caller couldn't tell it was a number)
      "order 41283095"               -> "order 4 1 2 8 3 0 9 5"  (not "forty-one million...")
    Dates (2026-12-11), prices (₹1,298), sizes ("28, 30, 32") and amounts are untouched."""
    names = _NUMBER_NAMES.get(language, _NUMBER_NAMES["en"])
    word = _DIGIT_WORD.get(language, "digit")

    def n_digit(m: re.Match) -> str:
        n = int(m.group(1))
        return f"{names[n] if n < len(names) else n} {word}"

    def cued_id(m: re.Match) -> str:
        digits = m.group(3)
        count = len(re.findall(r"\d", digits))
        # Phase 6: "नंबर 3210" / "number 3210" = the end of a phone number, not 3,210
        money = re.match(r"\s*(?:rupees|rs\b|रुपये|रुपए)", m.string[m.end():], re.IGNORECASE)
        if count < MIN_ID_DIGITS and not (count == 4 and m.group(1).lower() in ("number", "नंबर")
                                          and not m.group(2).strip() and not money):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{_one_by_one(digits)}"

    text = _N_DIGIT.sub(n_digit, text)
    text = _HYPHENED_DIGITS.sub(lambda m: _one_by_one(m.group(0)), text)
    text = _CUED_ID.sub(cued_id, text)
    text = _ENDING_DIGITS.sub(lambda m: f"{m.group(1)}{m.group(2)}{_one_by_one(m.group(3))}", text)
    return _LONG_ID.sub(lambda m: _one_by_one(m.group(0)), text)


def create_tts(lang, meter: CreditMeter, pronunciations: dict[str, str] | None = None,
               extra_transforms=()):
    """The voice service for this call. Every text passes three transforms first:
    strip [END_CALL] (never spoken), fix words the voice mispronounces (the business
    profile's "pronunciations"), then the credit meter (counts what IS spoken).
    extra_transforms run after [END_CALL] is stripped (4.4: the name guard).
    Only the AUDIO changes - the transcript and Gemini still see the original words."""
    fixes = dict(pronunciations or {})

    async def pronounce(text: str, _text_type) -> str:
        return fix_pronunciation(speak_numbers(tidy_text(text), lang.code), fixes)

    transforms = ([("*", strip_end_call)] + [("*", t) for t in extra_transforms]
                  + [("*", pronounce), ("*", meter.count)])

    if PROVIDER == "sarvam":
        from pipecat.services.sarvam.tts import SarvamTTSService, SarvamTTSSettings
        return SarvamTTSService(
            api_key=os.environ["SARVAM_API_KEY"],
            sample_rate=SAMPLE_RATE,
            settings=SarvamTTSSettings(
                model=SARVAM_MODEL,
                voice=SARVAM_SPEAKER,
                language=lang.sarvam_language,
                pace=SARVAM_PACE,
            ),
            text_transforms=transforms,
        )

    if PROVIDER == "cartesia":
        from pipecat.services.cartesia.tts import (
            CartesiaTTSService, CartesiaTTSSettings, GenerationConfig)
        return CartesiaTTSService(
            api_key=os.environ["CARTESIA_API_KEY"],
            sample_rate=SAMPLE_RATE,
            settings=CartesiaTTSSettings(
                model=os.getenv("TTS_MODEL", "sonic-3"),
                voice=CARTESIA_VOICE,
                language=lang.tts_language,
                # 1.0 felt rushed, 0.9 felt slow - pick with voice_speed_samples.py
                generation_config=GenerationConfig(speed=CARTESIA_SPEED),
            ),
            text_transforms=transforms,
        )

    raise ValueError(f"unknown TTS_PROVIDER '{PROVIDER}' (use 'sarvam' or 'cartesia')")


# ---------------------------------------------------------------- fixed phrases
def synthesize_once(text: str, lang, speaker: str | None = None) -> bytes:
    """One plain (non-streaming) request -> raw 16-bit mono PCM at SAMPLE_RATE.
    speaker overrides SARVAM_SPEAKER (used to compare voices)."""
    if PROVIDER == "sarvam":
        r = httpx.post(
            "https://api.sarvam.ai/text-to-speech",
            headers={"api-subscription-key": os.environ["SARVAM_API_KEY"]},
            json={"text": text, "target_language_code": lang.sarvam_language,
                  "speaker": speaker or SARVAM_SPEAKER, "model": SARVAM_MODEL,
                  "pace": SARVAM_PACE,
                  "speech_sample_rate": SAMPLE_RATE},
            timeout=30,
        )
        r.raise_for_status()
        wav_bytes = base64.b64decode(r.json()["audios"][0])   # Sarvam returns a WAV file
        with wave.open(io.BytesIO(wav_bytes)) as w:
            return w.readframes(w.getnframes())

    from tts import synthesize   # phase1 Cartesia helper
    return synthesize(text, sample_rate=SAMPLE_RATE, language=lang.tts_language,
                      speed=CARTESIA_SPEED).audio.tobytes()


def phrase_audio(text: str, lang, name: str = "phrase") -> tuple[bytes, bool]:
    """A FIXED phrase (greeting, "are you still there?", ...) as audio.
    Returns (pcm, made_now). Pays only the first time; later calls read the file."""
    voice = SARVAM_SPEAKER if PROVIDER == "sarvam" else CARTESIA_VOICE
    speed = SARVAM_PACE if PROVIDER == "sarvam" else CARTESIA_SPEED
    key = hashlib.sha1(f"{PROVIDER}|{voice}|{speed}|{text}".encode()).hexdigest()[:12]
    path = CACHE_DIR / f"{name}_{PROVIDER}_{lang.code}_{key}.wav"

    if path.exists():
        with wave.open(str(path)) as w:
            return w.readframes(w.getnframes()), False

    pcm = synthesize_once(text, lang)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    add_to_total(PROVIDER, len(text))
    return pcm, True


def greeting_audio(text: str, lang) -> tuple[bytes, bool]:
    return phrase_audio(text, lang, "greeting")
