"""Step 2.6 - deciding when the caller has FINISHED talking (end of turn).

Pipecat's smart-turn model makes the main call: after every pause it says
COMPLETE ("they're done -> reply now") or INCOMPLETE ("they're mid-thought -> wait").
Live calls showed it gets two situations wrong, so we add two rules on top:

1. 🐢 PATIENT MODE - reading out a number.
       Sneha: "Can you tell me your order number?"
       You:   "One four..."  (pause)  "...two eight three"
   Smart-turn ended the turn at the pause, so the number got split in two.
   Rule: if Sneha asked for a number ("order number", "OTP", "नंबर"...) - or the
   caller mentioned one - AND the caller's words so far END in a digit / number
   word, wait PATIENT_WAIT_SECONDS before ending the turn. Speaking again cancels
   the wait, so "14" + "283" arrive together as "14 283".

2. 🐇 QUICK END - short, finished answers.
       You: "Shashank."  /  "Okay. Thank you."  /  "Bye."
   Smart-turn often says INCOMPLETE on very short answers, so we waited the full
   1.5 s safety timeout (≈2 s total) every time. In every such turn from our test
   calls, Deepgram had ended the text with . ? or ! - a finished sentence.
   Rule: smart-turn unsure + text ends in . ? ! । -> end after QUICK_END_SECONDS.

Everything else is unchanged: smart-turn COMPLETE -> reply at once; smart-turn
INCOMPLETE without punctuation -> the 1.5 s safety timeout (streaming_agent.py).
"""

import asyncio
import os

from loguru import logger

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.frames.frames import TranscriptionFrame, VADUserStoppedSpeakingFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

from interruptions import _words

PATIENT_WAIT = float(os.getenv("PATIENT_WAIT_SECONDS", "2.5"))   # 🐢 after the last digit
QUICK_END = float(os.getenv("QUICK_END_SECONDS", "0.6"))         # 🐇 after "Shashank."
SENTENCE_END = (".", "?", "!", "।")


# --- the rules, as plain functions (easy to test without audio) ---------------------

def last_agent_words(context: LLMContext) -> str:
    """What Sneha said last (the newest assistant message)."""
    for msg in reversed(context.messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            return str(content)
    return ""


def mentions(text: str, phrases: tuple[str, ...]) -> bool:
    """True if any phrase appears in text (whole words; multi-word phrases as substrings)."""
    low = text.lower()
    words = set(_words(low))
    return any((p in low) if " " in p else (p in words) for p in phrases)


def ends_with_number(text: str, number_words: tuple[str, ...]) -> bool:
    """'...one four' / '14' / '१४' -> True. 'I'm worried.' -> False."""
    words = _words(text.lower())
    if not words:
        return False
    last = words[-1].replace("-", "")
    return last.isdigit() or last in number_words   # isdigit() also accepts Devanagari ०-९


def wants_patience(agent_said: str, caller_said: str,
                   request_words: tuple[str, ...], number_words: tuple[str, ...]) -> bool:
    """🐢 Rule 1: is the caller in the middle of reading out a number?"""
    if not ends_with_number(caller_said, number_words):
        return False
    return mentions(agent_said, request_words) or mentions(caller_said, request_words)


def sounds_finished(caller_said: str) -> bool:
    """🐇 Rule 2: did Deepgram end the caller's words with a full stop / ? / ! ?"""
    return caller_said.rstrip().endswith(SENTENCE_END)


# --- the Pipecat strategy -------------------------------------------------------------

class TurnEndStrategy(TurnAnalyzerUserTurnStopStrategy):
    """Pipecat's smart-turn end-of-turn detector + our two timing rules.

    How it hooks in: smart-turn ends a turn by calling report_user_turn_stopped().
    We can (a) hold that call back while the caller is mid-number, or (b) end the
    turn ourselves sooner when smart-turn is unsure about a finished short answer.
    Either way it's one timer; new speech cancels it (Pipecat calls
    _discard_pending_end_of_turn() whenever the VAD hears the caller again).
    """

    def __init__(self, context: LLMContext, request_words: tuple[str, ...],
                 number_words: tuple[str, ...], patient_secs: float = PATIENT_WAIT,
                 quick_secs: float = QUICK_END, **kwargs):
        kwargs.setdefault("turn_analyzer", LocalSmartTurnAnalyzerV3())
        super().__init__(**kwargs)
        self._context = context
        self._request_words = tuple(w.lower() for w in request_words)
        self._number_words = tuple(w.lower() for w in number_words)
        self._patient_secs = patient_secs
        self._quick_secs = quick_secs
        self._heard = ""                        # everything the caller said this turn
        self._timer: asyncio.Task | None = None
        self._timer_kind = ""                   # "patient" or "quick"

    def _patient(self) -> bool:
        return self._patient_secs > 0 and wants_patience(
            last_agent_words(self._context), self._heard,
            self._request_words, self._number_words)

    def _quick(self) -> bool:
        # Only when smart-turn said INCOMPLETE - if it said COMPLETE we reply at once anyway.
        return self._quick_secs > 0 and not self._turn_complete and sounds_finished(self._heard)

    # While our timer runs, the aggregator's 1.5 s stop-timeout must not end the
    # turn behind our back (that was exactly how numbers got split before).
    @property
    def decision_scheduled(self) -> bool:
        return self._timer is not None

    # --- hooks into Pipecat's strategy --------------------------------------------

    async def _handle_transcription(self, frame: TranscriptionFrame):
        self._heard = f"{self._heard} {frame.text}".strip()
        await super()._handle_transcription(frame)
        if not self._vad_user_speaking:       # words arrived AFTER the caller paused
            await self._apply_rules()

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        await super()._handle_vad_user_stopped_speaking(frame)   # smart-turn decides here
        await self._apply_rules()               # words arrived BEFORE the pause

    async def report_user_turn_stopped(self, **kwargs):
        if self._patient():
            await self._start_timer("patient", **kwargs)   # 🐢 wait first, report later
            return
        await self._cancel_timer()               # smart-turn is sure -> no need to wait
        await super().report_user_turn_stopped(**kwargs)

    async def _discard_pending_end_of_turn(self):
        await self._cancel_timer()               # the caller spoke again (or turn ended)
        await super()._discard_pending_end_of_turn()

    async def _reset(self):
        self._heard = ""
        await super()._reset()

    async def cleanup(self):
        await self._cancel_timer()
        await super().cleanup()

    # --- the timer -------------------------------------------------------------------

    async def _apply_rules(self):
        if self._patient():
            await self._start_timer("patient")
        elif self._quick():
            await self._start_timer("quick")

    async def _start_timer(self, kind: str, **kwargs):
        if self._timer is not None:
            if self._timer_kind == kind or self._timer_kind == "patient":
                return                           # already waiting (patient beats quick)
            await self._cancel_timer()           # quick -> patient: digits just arrived
        secs = self._patient_secs if kind == "patient" else self._quick_secs
        if kind == "patient":
            print(f"🐢  number? waiting {secs:.1f}s in case you continue "
                  f"(heard \"{self._heard}\")", flush=True)
        self._timer_kind = kind
        self._timer = self.task_manager.create_task(
            self._wait_then_end(secs, kwargs), f"{self}::{kind}_wait")

    async def _wait_then_end(self, secs: float, kwargs: dict):
        try:
            await asyncio.sleep(secs)
        except asyncio.CancelledError:
            return
        self._timer = None
        logger.debug(f"{self}: {self._timer_kind} wait over - ending turn")
        await super().report_user_turn_stopped(**kwargs)

    async def _cancel_timer(self):
        task, self._timer = self._timer, None
        if task is not None:
            await self.task_manager.cancel_task(task)
