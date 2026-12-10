"""
turn_monitor.py - Phase 2, Step 2.3: SEE how the agent listens, live

How a turn ends in the streaming agent (3 layers working together):

    you speak ─────────────┐ you stop
                           │
  1. Silero VAD  (ML, ~1 ms per 32 ms chunk, runs on your CPU)
       "is this human speech?"  -> after stop_secs (0.2 s) of non-speech: 🔇 pause
                           │
  2. Deepgram (streaming STT over a WebSocket)
       sends INTERIM guesses while you talk ("hello my na..." -> "hello my name is")
       then a FINAL transcript for each phrase                    -> 📝
                           │
  3. Smart-turn v3 (ML, local) looks at the last ~8 s of AUDIO (tone, rhythm):
       "Was that the end of a thought, or just a pause?"
       Done + final transcript in   -> ✅ turn ended -> LLM starts
       Not done                     -> keep listening (max USER_TURN_STOP_TIMEOUT)

This observer watches the frames flowing through the pipeline (without being
part of it - Pipecat "observers" see every frame) and prints that story with
timings, so we can measure each layer instead of guessing:

    🎙  speech detected
        … hello my name is
    📝  "Hello, my name is Shashank."
    🔇  pause (VAD)
    ✅  turn ended            0.45 s after you stopped   <- turn detection
    🔊  Sneha speaking        1.10 s after you stopped   <- what you FEEL
                              (turn detection 0.45 s + LLM/TTS 0.65 s)

Step 2.4 opens up that "LLM/TTS" lump. The LLM already streams into the TTS
(Pipecat's default), but the TTS waits for a FULL SENTENCE before speaking:

        🧠 LLM first word     turn ended -> Gemini's first word arrives
        🔊 first word -> audio  Gemini keeps writing until the first sentence ends,
                                then Cartesia turns it into audio (its TTFB)
        🔈 audio -> speaker    first audio chunk -> actually playing
"""

import sys

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection


class TurnMonitor(BaseObserver):
    def __init__(self):
        # Only the first push of each frame (not every hop between processors).
        super().__init__(observe_every_push=False)
        self._speech_end: float | None = None  # when you ACTUALLY stopped talking
        self._turn_end: float | None = None    # when the agent decided your turn was over
        self._bot_speaking = False
        self._interim_shown = False
        self.waits: list[float] = []           # per reply: you stopped -> Sneha audible
        self.detections: list[float] = []      # per reply: you stopped -> turn ended
        # Step 2.4: what happens AFTER the turn ends (the old "LLM/TTS" lump)
        self._first_token: float | None = None # Gemini's first word arrived
        self._first_audio: float | None = None # Cartesia's first audio chunk arrived
        self._tts_ttfb: float | None = None    # Cartesia: sentence sent -> first audio
        self.llm_waits: list[float] = []       # per reply: turn ended -> first LLM word
        self.text_to_audio: list[float] = []   # per reply: first LLM word -> first audio
        self.tts_ttfbs: list[float] = []       # per reply: Cartesia's own TTFB

    def _line(self, text: str) -> None:
        if self._interim_shown:                # finish the "…" line we kept rewriting
            print()
            self._interim_shown = False
        print(text, flush=True)

    async def on_push_frame(self, data: FramePushed):
        # Many frames are broadcast both ways; looking at one direction avoids duplicates.
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        f, t = data.frame, data.timestamp / 1e9   # pipeline clock, in seconds

        if isinstance(f, VADUserStartedSpeakingFrame):
            # You spoke again while a reply was still on its way -> it gets cancelled.
            # Say WHERE it was stuck, so a lost reply is never a mystery.
            # (turn_end after speech_end = THIS turn ended; otherwise it's just a
            #  mid-sentence pause and no reply was expected yet)
            if (self._turn_end is not None and self._speech_end is not None
                    and self._turn_end > self._speech_end and not self._bot_speaking):
                waited = t - self._turn_end
                if self._first_token is None:
                    where = "🧠 LLM still thinking - no first word yet"
                elif self._first_audio is None:
                    where = "🔊 waiting for TTS audio"
                else:
                    where = "🔈 audio not playing yet"
                self._line(f"⌛  no reply after {waited:.1f} s ({where}) - you spoke again")
            self._speech_end = None
            self._line("🎙  speech detected")

        elif isinstance(f, UserStartedSpeakingFrame) and self._bot_speaking:
            self._line("⚡  you interrupted Sneha -> she stops, the unspoken rest is dropped")

        elif isinstance(f, InterimTranscriptionFrame):
            # Rewrite one line in place: watch Deepgram change its mind as you talk.
            sys.stdout.write(f"\r    … {f.text[-70:]:<72}")
            sys.stdout.flush()
            self._interim_shown = True

        elif isinstance(f, TranscriptionFrame):
            self._line(f'📝  "{f.text}"')

        elif isinstance(f, VADUserStoppedSpeakingFrame):
            # The VAD only reports a stop after stop_secs of quiet, so you
            # really stopped stop_secs earlier.
            self._speech_end = t - (f.stop_secs or 0)
            self._line(f"🔇  pause (VAD, {f.stop_secs:.1f}s of quiet)")

        # ---- Step 2.4: the three hops between "turn ended" and "Sneha speaking" ----
        elif isinstance(f, LLMTextFrame):
            if self._turn_end is not None and self._first_token is None:
                self._first_token = t             # 🧠 Gemini's first word

        elif isinstance(f, TTSAudioRawFrame):
            # Only audio AFTER this reply's first word counts: right after an
            # interruption, leftover audio of the cancelled reply can still arrive.
            if (self._turn_end is not None and self._first_audio is None
                    and self._first_token is not None and t >= self._first_token):
                self._first_audio = t             # 🔊 the TTS's first audio chunk

        elif isinstance(f, MetricsFrame):
            # Pipecat's own stopwatch (enable_metrics=True). Cartesia's TTFB =
            # first sentence sent -> first audio back: the TTS part of the gap.
            for d in f.data:
                if (isinstance(d, TTFBMetricsData) and "TTS" in d.processor
                        and d.value > 0 and self._tts_ttfb is None
                        and self._turn_end is not None):
                    self._tts_ttfb = d.value

        elif isinstance(f, UserStoppedSpeakingFrame):
            self._turn_end = t
            self._first_token = self._first_audio = self._tts_ttfb = None
            if self._speech_end is not None:
                d = t - self._speech_end
                self.detections.append(d)
                self._line(f"✅  turn ended            {d:.2f} s after you stopped")
            else:
                self._line("✅  turn ended")

        elif isinstance(f, BotStartedSpeakingFrame):
            self._bot_speaking = True
            if self._speech_end is not None and self._turn_end is not None:
                wait = t - self._speech_end
                self.waits.append(wait)
                self._line(
                    f"🔊  Sneha speaking        {wait:.2f} s after you stopped\n"
                    f"{'':28}(turn detection {self._turn_end - self._speech_end:.2f} s"
                    f" + LLM/TTS {t - self._turn_end:.2f} s)"
                )
                self._print_breakdown(t)
                self._speech_end = None   # count each reply once
            else:
                self._line("🔊  Sneha speaking")

        elif isinstance(f, BotStoppedSpeakingFrame):
            self._bot_speaking = False

    def _print_breakdown(self, speaking: float) -> None:
        """Step 2.4: split the 'LLM/TTS' lump into its three hops."""
        if self._first_token is None or self._first_audio is None:
            return   # e.g. a reply that didn't come from the LLM - nothing to split
        llm = self._first_token - self._turn_end           # 🧠 Gemini thinking
        gap = self._first_audio - self._first_token        # ✍ wait for sentence + 🔊 Cartesia
        play = speaking - self._first_audio                # 🔈 audio reaching the speaker
        self.llm_waits.append(llm)
        self.text_to_audio.append(gap)
        tts = ""
        if self._tts_ttfb is not None:
            self.tts_ttfbs.append(self._tts_ttfb)
            tts = f"  (TTS TTFB {self._tts_ttfb:.2f} s, rest = waiting for a full sentence)"
        pad = " " * 28
        self._line(
            f"{pad}🧠 LLM first word     {llm:.2f} s\n"
            f"{pad}🔊 first word -> audio {gap:.2f} s{tts}\n"
            f"{pad}🔈 audio -> speaker    {play:.2f} s"
        )

    def summary(self) -> str:
        if not self.waits:
            return "⏱  no complete turns measured"
        avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
        lines = (
            f"⏱  {len(self.waits)} replies | you waited: avg {avg(self.waits):.2f}s, "
            f"best {min(self.waits):.2f}s, worst {max(self.waits):.2f}s"
            + (f" | turn detection avg {avg(self.detections):.2f}s" if self.detections else "")
        )
        if self.llm_waits:
            lines += (
                f"\n   after the turn ended: LLM first word avg {avg(self.llm_waits):.2f}s"
                f" | first word -> audio avg {avg(self.text_to_audio):.2f}s"
                + (f" (TTS TTFB avg {avg(self.tts_ttfbs):.2f}s)" if self.tts_ttfbs else "")
            )
        return lines
