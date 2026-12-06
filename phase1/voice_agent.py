"""
voice_agent.py - Phase 1, Step 1.5: the full voice loop

    🎤 mic + VAD -> 📝 Deepgram STT -> 🧠 Gemini -> 🔊 Cartesia TTS -> speaker -> 🎤 ...

Nothing new about the conversation itself: CallSession (conversation_flow.py) already
handles greeting, silence and hang-up. We just give it VOICE "ears and mouth"
instead of keyboard and print - that's the payoff of dependency injection.

Every turn prints a latency breakdown so you can see where the caller's wait goes.

Run from the project root (use headphones if your mic picks up the speaker):
    python phase1/voice_agent.py                  # English
    python phase1/voice_agent.py --language hi    # Hindi / Hinglish
"""

import os
import time

from dotenv import load_dotenv

from audio_io import (END_SILENCE_MS, RECORDINGS_DIR, calibrate_noise, current_mic_name,
                      play, record_utterance, save_wav)
from conversation_flow import (DEFAULT_LANGUAGE, GREETING_TIMEOUT, MAX_SILENCE_PROMPTS,
                               REPLY_TIMEOUT, CallSession)
from languages import LanguageConfig, get_language
import stt
import tts
from stt import STTError, transcribe
from tts import TTSError, synthesize

load_dotenv()

# Speech must be this many times louder than the room's background noise...
VAD_NOISE_MULTIPLIER = float(os.getenv("VAD_NOISE_MULTIPLIER", "4"))
# ...and never below this absolute loudness (protects against a near-silent room)...
VAD_MIN_RMS = float(os.getenv("VAD_MIN_RMS", "300"))
# ...and never ABOVE this: normal speech is ~1000-5000, so a higher threshold would
# make the agent deaf (this happened once: threshold 30950, nothing was heard).
VAD_MAX_THRESHOLD = float(os.getenv("VAD_MAX_THRESHOLD", "3000"))


class VoiceIO:
    """The agent's voice 'ears' (listen) and 'mouth' (speak), plus turn timing."""

    def __init__(self, lang: LanguageConfig) -> None:
        self.lang = lang      # tells STT how to listen and TTS how to speak
        print(f"🎙️  Microphone: {current_mic_name()}")
        print("🤫 Calibrating - please stay quiet for a moment...")
        noise = calibrate_noise(1.0)
        wanted = noise * VAD_NOISE_MULTIPLIER
        self.threshold = min(max(wanted, VAD_MIN_RMS), VAD_MAX_THRESHOLD)
        print(f"   room noise RMS={noise:.0f} -> speech threshold={self.threshold:.0f}")
        if wanted > VAD_MAX_THRESHOLD:
            print(f"   ⚠️  Very noisy (wanted {wanted:.0f}, capped at {VAD_MAX_THRESHOLD:.0f}). "
                  f"Background sounds may be mistaken for speech - try a quieter spot.")
        print()
        self._speech_end: float | None = None   # when the caller stopped talking
        self._stt_ms = 0.0
        self._turn = 0

    # ---- ears ----
    def listen(self, timeout: float) -> "str | None":
        print(f"🎤 Listening... (up to {timeout:.0f}s for you to start)")
        audio = record_utterance(timeout, self.threshold)
        if audio is None:
            print("   (silence)")
            return None
        # VAD waits END_SILENCE after the last word, so the caller actually stopped
        # talking that long ago. Count that wait too - the caller feels it.
        self._speech_end = time.perf_counter() - END_SILENCE_MS / 1000

        self._turn += 1
        save_wav(audio, RECORDINGS_DIR / "last_turn.wav")   # handy for debugging
        try:
            t = transcribe(audio, language=self.lang.stt_language)
        except STTError as e:
            print(f"   [STT error: {e}]")
            return None
        self._stt_ms = t.latency_ms
        if not t.text:
            print("   (noise, no words recognised)")
            return None
        print(f"You  : {t.text}   [confidence {t.confidence:.2f}]")
        return t.text

    # ---- mouth ----
    def speak(self, text: str) -> None:
        print(f"Agent: {text}")
        try:
            s = synthesize(text, language=self.lang.tts_language)
        except TTSError as e:
            print(f"   [TTS error: {e}]")
            return

        if self._speech_end is not None:
            # Total silence the caller sat through, from their last word to our first sound.
            waited = time.perf_counter() - self._speech_end
            vad_s = END_SILENCE_MS / 1000
            other = waited - vad_s - self._stt_ms / 1000 - s.latency_ms / 1000
            print(f"   ⏱️ caller waited {waited:.1f}s = VAD {vad_s:.1f}s + STT {self._stt_ms / 1000:.1f}s"
                  f" + LLM ~{other:.1f}s + TTS {s.latency_ms / 1000:.1f}s")
            self._speech_end = None
        play(s.audio, s.sample_rate)


def main(language: str = DEFAULT_LANGUAGE) -> None:
    # In production your platform sends this when the caller taps English / हिंदी.
    lang = get_language(language)
    print(f"📞 Voice agent - Phase 1 (batch mode) - language: {lang.name}")
    print(f"   Greets after {GREETING_TIMEOUT:.0f}s of silence, waits {REPLY_TIMEOUT:.0f}s for replies, "
          f"hangs up after {MAX_SILENCE_PROMPTS} unanswered prompts. Say 'bye' to end.")
    print("   💡 Use headphones if possible, so the mic doesn't hear the agent.\n")
    io = VoiceIO(lang)
    session = CallSession(listen=io.listen, speak=io.speak, language=lang.code)

    # Open all three connections BEFORE the caller speaks, so their first
    # sentence doesn't pay the handshakes (~1.8 s measured cold vs warm).
    t0 = time.perf_counter()
    stt.warm_up()
    tts.warm_up()
    session.llm.warm_up()
    print(f"🔌 Connections warmed up in {(time.perf_counter() - t0) * 1000:.0f} ms\n")

    try:
        session.run()
    except KeyboardInterrupt:
        print("\n📞 Hung up (Ctrl+C).")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Talk to the voice agent.")
    p.add_argument("--language", default=DEFAULT_LANGUAGE,
                   help="en (English) or hi (Hindi / Hinglish)")
    main(p.parse_args().language)
