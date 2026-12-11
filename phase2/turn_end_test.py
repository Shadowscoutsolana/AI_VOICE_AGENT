"""turn_end_test.py - Phase 4 fixes from the 4.3 live call, tested without audio (free).

    python phase2/turn_end_test.py

1. 🐢 patient mode: stop waiting once a whole order number (8 digits) is in, and wait
   when a caller reads a number nobody asked for. The caller lines are the REAL partial
   transcripts from call_20261211_180355, pause by pause.
2. 🔊 speak_numbers: "8-digit" was spelled out by the voice; "5-4-2-2-6-1" had hyphens.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "phase1"), str(ROOT / "phase2")]
sys.stdout.reconfigure(encoding="utf-8")

from languages import get_language  # noqa: E402
from turn_end import count_digits, wants_patience  # noqa: E402
from voice import speak_numbers, tidy_text  # noqa: E402

passed = failed = 0


def check(label, got, want):
    global passed, failed
    ok = got == want
    passed += ok
    failed += not ok
    print(f"{'✅' if ok else '❌'} {label} -> {got!r}" + ("" if ok else f"  (wanted {want!r})"))


print("— counting spoken digits —")
for text, want in [("Four 1 2 8. 3. Zero. 95.", 8), ("5. 27 1 0 4. 6 8.", 8),
                   ("Double seven, 31 05 84", 8), ("forty one, twenty-eight, thirty, ninety five", 8),
                   ("चार एक दो आठ तीन शून्य नौ पाँच", 8), ("41283095", 8), ("triple nine", 3),
                   ("My lamb powder.", 0), ("size 42", 2), ("Shashank.", 0)]:
    check(f"count_digits({text!r})", count_digits(text), want)

en, hi = get_language("en"), get_language("hi")


def patient(agent, caller, lang=en):
    return wants_patience(agent, caller, lang.number_request_words, lang.number_words,
                          lang.order_words)


ASKED = "I can check that for you. Could you please tell me your 8-digit order number?"
print("— she asked for the order number: wait while digits come, stop at 8 —")
for caller, want in [("Four", True), ("Four 1 2 8.", True), ("Four 1 2 8. 3. Zero.", True),
                     ("Four 1 2 8. 3. Zero. 95.", False)]:           # 8 digits: whole number
    check(f"asked, heard {caller!r}", patient(ASKED, caller), want)
ASKED2 = "Sure, I can check that. What's the 8-digit order number?"
for caller, want in [("5. 27 1 0 4.", True), ("5. 27 1 0 4. 6 8.", False)]:
    check(f"asked, heard {caller!r}", patient(ASKED2, caller), want)

print("— nobody asked: a caller reading digits is still reading a number —")
ELSE = "Is there anything else I can help you with today?"
for caller, want in [("Double seven,", True), ("Double seven, 31", True),
                     ("Double seven, 31 05 84", True),   # no "order" said this turn -> keep waiting
                     ("My order is double seven 31 05 84", False),   # "order" + 8 digits -> done
                     ("I want size 7", False),           # one digit: not reading a number
                     ("I want 2 kurtas.", False)]:       # ends in a word
    check(f"not asked, heard {caller!r}", patient(ELSE, caller), want)

print("— phone numbers are longer: 8 digits must NOT end the turn —")
PHONE = "Could you tell me your 10-digit phone number?"
check("phone, 8 digits so far", patient(PHONE, "98765 432"), True)

print("— Hindi —")
ASKED_HI = "क्या आप अपना 8-digit ऑर्डर नंबर बता सकते हैं?"
check("hi asked, 4 digits", patient(ASKED_HI, "चार एक दो आठ", hi), True)
check("hi asked, 8 digits", patient(ASKED_HI, "चार एक दो आठ तीन शून्य नौ पाँच", hi), False)

print("— what the voice is given —")
for text, lang, want in [
        ("Could you please tell me your 8-digit order number?", "en",
         "Could you please tell me your eight digit order number?"),
        ("What's the 8 digit order number?", "en", "What's the eight digit order number?"),
        ("क्या आप अपना पूरा 8-digit order number दोबारा बता सकते हैं?", "hi",
         "क्या आप अपना पूरा आठ डिजिट order number दोबारा बता सकते हैं?"),
        ("your ticket number is 5-4-2-2-6-1.", "en", "your ticket number is 5 4 2 2 6 1."),
        ("Your order 41283095 arrives on 2026-12-13 and costs 1,299 rupees.", "en",
         "Your order 4 1 2 8 3 0 9 5 arrives on 2026-12-13 and costs 1,299 rupees."),
        # live call #2: read as "fifty-four, twenty-seven, forty-four" -> caller confused
        ("I've opened a support ticket for you, and your ticket number is 54, 27, 44.", "en",
         "I've opened a support ticket for you, and your ticket number is 5 4 2 7 4 4."),
        ("Your ticket is 542 744.", "en", "Your ticket is 5 4 2 7 4 4."),
        ("आपका टिकट नंबर 542744 है।", "hi", "आपका टिकट नंबर 5 4 2 7 4 4 है।"),
        # left alone: money, sizes, small counts, years
        ("The total was ₹12,499, and the refund of ₹1,298 is done.", "en",
         "The total was ₹12,499, and the refund of ₹1,298 is done."),
        ("We have sizes 28, 30, 32 and 34.", "en", "We have sizes 28, 30, 32 and 34."),
        ("That's 2 items, delivered in 2026.", "en", "That's 2 items, delivered in 2026."),
        ("The number of items is 3.", "en", "The number of items is 3."),
        ("Orders above 12000 rupees ship free.", "en", "Orders above 12000 rupees ship free."),
        ("UPI refunds take 2-4 business days.", "en", "UPI refunds take 2-4 business days.")]:
    check(f"speak_numbers({text[:40]!r}...)", speak_numbers(text, lang), want)


check("tidy_text: \"I can 't change\"", tidy_text("I can 't change it, it 's shipped."),
      "I can't change it, it's shipped.")
check("tidy_text: quotes left alone", tidy_text("tap 'Return' in the app"), "tap 'Return' in the app")

# --- the real Pipecat strategy, timed like live call #2 -------------------------------
# Smart-turn said INCOMPLETE at the pause, Deepgram had only sent "773105." -> our 🐢 wait
# started; "84." arrived 0.2 s later. Before the fix the wait still ran its full 2.5 s.
import asyncio  # noqa: E402
import time  # noqa: E402

from pipecat.frames.frames import TranscriptionFrame  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402
from turn_end import TurnEndStrategy  # noqa: E402


class NoAnalyzer:                       # stands in for smart-turn (not used in this path)
    def set_sample_rate(self, *_): pass
    async def cleanup(self): pass


async def turn_ends_after(agent_said, pieces, wait=1.0):
    """Feed the caller's text pieces (text, seconds before it arrives) after a pause
    where smart-turn said INCOMPLETE. Returns seconds until the turn ended, or None."""
    ctx = LLMContext(messages=[{"role": "assistant", "content": agent_said}])
    s = TurnEndStrategy(ctx, en.number_request_words, en.number_words, en.order_words,
                        patient_secs=wait, turn_analyzer=NoAnalyzer())
    s._task_manager = TaskManager(loop=asyncio.get_running_loop())
    ended = []
    s.add_event_handler("on_user_turn_stopped", lambda *_: ended.append(time.perf_counter()))
    s._vad_user_speaking, s._vad_stopped, s._turn_complete = False, True, False
    t0 = time.perf_counter()
    for text, delay in pieces:
        await asyncio.sleep(delay)
        await s._handle_transcription(TranscriptionFrame(text, "caller", "now", finalized=True))
    while not ended and time.perf_counter() - t0 < wait + 0.5:
        await asyncio.sleep(0.02)
    await s.cleanup()
    return round(ended[0] - t0, 2) if ended else None


async def strategy_checks():
    print("— the real strategy, live-call timing —")
    took = await turn_ends_after(ASKED, [("773105.", 0.0), ("84.", 0.2)])
    check("order: '84' arrives during the wait -> ends at once", took is not None and took < 0.4, True)
    took = await turn_ends_after(ASKED, [("773105.", 0.0)])
    check("order: only 6 digits -> waits the full time", took is not None and took >= 0.9, True)
    took = await turn_ends_after(PHONE, [("98765", 0.0), ("432.", 0.2)])
    check("phone: 8 digits is not complete -> keeps waiting", took is not None and took >= 0.9, True)

asyncio.run(strategy_checks())

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
