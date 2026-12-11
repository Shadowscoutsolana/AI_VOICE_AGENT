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
   Phase 4 additions (from the 4.3 live call):
   - COMPLETE: when an order is being talked about and ORDER_NUMBER_DIGITS (8) digits
     have been heard, the number is whole - stop waiting (it cost ~2.5 s per lookup).
   - UNPROMPTED: a caller reading 2+ digits without being asked ("Double seven, 31,
     05, 84") is reading a number too - before, every pause ended the turn (5 turns).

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
ORDER_NUMBER_DIGITS = int(os.getenv("ORDER_NUMBER_DIGITS", "8"))  # a whole order number
UNPROMPTED_MIN_DIGITS = 2      # digits that show the caller is reading a number unasked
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


# How many digits a spoken word stands for: "95" -> 2, "seven" -> 1, "double seven" -> 2,
# "forty one" -> 2, "eleven" -> 2. Deepgram usually writes digits, but not always.
_UNIT_WORDS = frozenset(
    "zero oh one two three four five six seven eight nine "
    "शून्य ज़ीरो जीरो एक दो तीन चार पाँच पांच छह छः सात आठ नौ "
    "ek do teen char chaar paanch panch chhe saat aath nau".split())
_TEEN_WORDS = frozenset("ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
                        "eighteen nineteen".split())
_TENS_WORDS = frozenset("twenty thirty forty fifty sixty seventy eighty ninety".split())
_REPEAT_WORDS = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3}


def count_digits(text: str) -> int:
    """'Four 1 2 8. 3. Zero. 95.' -> 8.  'Double seven, 31' -> 4.  'forty one' -> 2."""
    count, repeat, after_tens = 0, 1, False
    for token in _words(text):
        for word in token.split("-"):                 # "twenty-eight", "41-28"
            if not word:
                continue
            if word.isdigit():                        # also Devanagari ०-९
                count += len(word) + (repeat - 1 if len(word) == 1 else 0)
            elif word in _REPEAT_WORDS:
                repeat = _REPEAT_WORDS[word]
                continue
            elif word in _UNIT_WORDS:
                if not after_tens:                    # "forty ONE": already counted
                    count += repeat
            elif word in _TEEN_WORDS or word in _TENS_WORDS:
                count += 2
            repeat = 1
            after_tens = word in _TENS_WORDS
    return count


# Phase 6: not every number is an order number. What Sneha ASKED for says how long the
# whole number is - checked in this order ("the last four digits of the PHONE number on
# the ORDER" is 4 digits).
LAST_DIGITS_ASK = ("last four", "last 4", "आखिरी चार", "आख़िरी चार", "आखिरी 4", "आख़िरी 4")
PHONE_ASK = ("mobile", "phone", "मोबाइल", "फ़ोन", "फोन")
PHONE_DIGITS = 10


def expected_digits(agent_said: str, caller_said: str, order_words: tuple[str, ...]) -> int:
    """How many digits make the WHOLE number being read out; 0 = we don't know."""
    if mentions(agent_said, LAST_DIGITS_ASK):
        return 4
    if mentions(agent_said, PHONE_ASK):
        return PHONE_DIGITS
    if order_words and (mentions(agent_said, order_words) or mentions(caller_said, order_words)):
        return ORDER_NUMBER_DIGITS
    return 0


def number_complete(agent_said: str, caller_said: str, order_words: tuple[str, ...],
                    digits: int | None = None) -> bool:
    """The number being read is known (order number, mobile number, last 4 digits) and
    all of its digits are in -> nothing more is coming."""
    if not order_words:
        return False
    if digits is None:
        digits = expected_digits(agent_said, caller_said, order_words)
    return digits > 0 and count_digits(caller_said) >= digits


def wants_patience(agent_said: str, caller_said: str,
                   request_words: tuple[str, ...], number_words: tuple[str, ...],
                   order_words: tuple[str, ...] = ()) -> bool:
    """🐢 Rule 1: is the caller in the middle of reading out a number?"""
    if not ends_with_number(caller_said, number_words):
        return False
    if number_complete(agent_said, caller_said, order_words):
        return False                                   # all 8 digits are in
    return (mentions(agent_said, request_words) or mentions(caller_said, request_words)
            or count_digits(caller_said) >= UNPROMPTED_MIN_DIGITS)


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
                 number_words: tuple[str, ...], order_words: tuple[str, ...] = (),
                 patient_secs: float = PATIENT_WAIT, quick_secs: float = QUICK_END, **kwargs):
        kwargs.setdefault("turn_analyzer", LocalSmartTurnAnalyzerV3())
        super().__init__(**kwargs)
        self._context = context
        self._request_words = tuple(w.lower() for w in request_words)
        self._number_words = tuple(w.lower() for w in number_words)
        self._order_words = tuple(w.lower() for w in order_words)
        self._patient_secs = patient_secs
        self._quick_secs = quick_secs
        self._heard = ""                        # everything the caller said this turn
        self._timer: asyncio.Task | None = None
        self._timer_kind = ""                   # "patient" or "quick"
        self._timer_kwargs: dict = {}

    def _patient(self) -> bool:
        return self._patient_secs > 0 and wants_patience(
            last_agent_words(self._context), self._heard,
            self._request_words, self._number_words, self._order_words)

    def _number_done(self) -> bool:
        return number_complete(last_agent_words(self._context), self._heard, self._order_words)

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
        if self._timer_kind == "patient" and self._timer is not None and self._number_done():
            # 4.3 live call #2: at the pause Deepgram had only sent "773105"; "84" came
            # 0.2 s later, while we were already waiting -> the wait ran its full 2.5 s.
            print(f"🔢  all {ORDER_NUMBER_DIGITS} digits heard (\"{self._heard}\") - "
                  f"not waiting any longer", flush=True)
            kwargs = self._timer_kwargs
            await self._cancel_timer()
            await super().report_user_turn_stopped(**kwargs)
        elif self._patient():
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
        self._timer_kwargs = kwargs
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
