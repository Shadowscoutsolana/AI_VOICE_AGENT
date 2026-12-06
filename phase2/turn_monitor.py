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
"""

import sys

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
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

        elif isinstance(f, UserStoppedSpeakingFrame):
            self._turn_end = t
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
                self._speech_end = None   # count each reply once
            else:
                self._line("🔊  Sneha speaking")

        elif isinstance(f, BotStoppedSpeakingFrame):
            self._bot_speaking = False

    def summary(self) -> str:
        if not self.waits:
            return "⏱  no complete turns measured"
        avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
        return (
            f"⏱  {len(self.waits)} replies | you waited: avg {avg(self.waits):.2f}s, "
            f"best {min(self.waits):.2f}s, worst {max(self.waits):.2f}s"
            + (f" | turn detection avg {avg(self.detections):.2f}s" if self.detections else "")
        )
