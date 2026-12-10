"""
call_ender.py - Phase 2: hang up by itself after the goodbye

The LLM ends its goodbye with the tag [END_CALL] (same rule as Phase 1). Then
it depends on WHO closed the call:

  1. The CALLER closed it ("thank you", "bye" - see closing_phrases in languages.py)
        You:   "Okay, thank you."
        Sneha: "You're welcome, have a great day!"  [END_CALL]
        -> hang up right after she finishes (HANGUP_AFTER_THANKS_SECONDS, 0.5 s,
           so the last word isn't clipped)

  2. SNEHA decided to end it (the caller never said goodbye)
        -> wait HANGUP_WAIT_SECONDS (2.5 s): maybe the caller still wants something
           caller speaks -> cancel, the conversation simply continues
           silence       -> hang up

Both checks are needed: a "thank you" in the MIDDLE of a call ("thanks, and my
order...") never hangs up, because the LLM doesn't say goodbye there.

Why start the timer AFTER she finishes speaking (not when the tag arrives)? The
tag comes from the LLM long before the audio has played - hanging up then would
cut her goodbye off mid-sentence.

Where it sits in the pipeline:  llm -> CallEnder -> tts
  - downstream it sees the LLM's text (to spot the tag) and "user started speaking"
  - upstream it sees "bot stopped speaking", sent back by the speaker output
"""

import asyncio
import os
import sys
from pathlib import Path

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndWorkerFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase1"))
from conversation_flow import END_CALL_MARKER  # noqa: E402  (one definition, shared)

HANGUP_WAIT = float(os.getenv("HANGUP_WAIT_SECONDS", "2.5"))
HANGUP_AFTER_THANKS = float(os.getenv("HANGUP_AFTER_THANKS_SECONDS", "0.5"))


async def strip_end_call(text: str, _text_type) -> str:
    """TTS text transform: the caller must never HEAR the tag."""
    return text.replace(END_CALL_MARKER, "")


def last_caller_words(context: LLMContext) -> str:
    """The caller's most recent message, as the LLM saw it."""
    for msg in reversed(context.messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):   # multi-part message -> join the text parts
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            return str(content)
    return ""


class CallEnder(FrameProcessor):
    def __init__(self, context: LLMContext, closing_phrases: tuple[str, ...],
                 wait_secs: float = HANGUP_WAIT, after_thanks_secs: float = HANGUP_AFTER_THANKS):
        super().__init__()
        self._context = context
        self._closing = tuple(p.lower() for p in closing_phrases)
        self._wait = wait_secs
        self._after_thanks = after_thanks_secs
        self._reply = ""                    # the LLM reply being streamed right now
        self._hangup_in: float | None = None  # set when the last reply was a goodbye
        self._timer: asyncio.Task | None = None

    def _caller_closed(self) -> bool:
        said = last_caller_words(self._context).lower()
        return any(p in said for p in self._closing)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        # 1. Collect the reply. Tokens can split the tag ("[END", "_CALL]"),
        #    so check the WHOLE reply once it's finished.
        if isinstance(frame, LLMFullResponseStartFrame):
            self._reply = ""
        elif isinstance(frame, LLMTextFrame):
            self._reply += frame.text
        elif isinstance(frame, LLMFullResponseEndFrame):
            if END_CALL_MARKER not in self._reply:
                self._hangup_in = None
            elif self._caller_closed():
                self._hangup_in = self._after_thanks   # caller said thanks/bye -> now
            else:
                self._hangup_in = self._wait           # Sneha's idea -> give a chance
            # Safety net: a reply that is ONLY the tag has nothing to speak, so
            # "bot stopped speaking" never comes - start the countdown right away
            # (live test: the call hung in silence for 17 s).
            if (self._hangup_in is not None and not self._timer
                    and not self._reply.replace(END_CALL_MARKER, "").strip()):
                print(f"⏳  silent goodbye (tag only) - hanging up in {self._wait:.1f} s "
                      "unless you speak", flush=True)
                self._hangup_in = self._wait
                self._timer = self.create_task(self._hang_up_later(self._wait))

        # 2. Goodbye finished playing -> start the countdown.
        elif (isinstance(frame, BotStoppedSpeakingFrame)
              and self._hangup_in is not None and not self._timer):
            if self._hangup_in == self._after_thanks:
                print("👋  you said goodbye - hanging up", flush=True)
            else:
                print(f"⏳  goodbye said - hanging up in {self._hangup_in:.1f} s "
                      "unless you speak", flush=True)
            self._timer = self.create_task(self._hang_up_later(self._hangup_in))

        # She resumed (a pause between sentences, not the end) -> not finished yet.
        elif isinstance(frame, BotStartedSpeakingFrame):
            await self._cancel_timer()

        # 3. Caller spoke -> stay on the line; the LLM answers as usual.
        elif isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
            if self._timer:
                print("↩  you spoke - staying on the call", flush=True)
            self._hangup_in = None
            await self._cancel_timer()

        await self.push_frame(frame, direction)

    async def _cancel_timer(self) -> None:
        if self._timer:
            await self.cancel_task(self._timer)
            self._timer = None

    async def _hang_up_later(self, delay: float) -> None:
        await asyncio.sleep(delay)
        self._timer = None
        print("📴  call ended", flush=True)
        # Graceful end: frames already queued are flushed, the recorder saves.
        await self.push_frame(EndWorkerFrame(reason="call finished"))
