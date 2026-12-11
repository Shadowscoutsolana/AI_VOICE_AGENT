"""name_guard_test.py - Phase 4.4: the caller's name only in the thank-you and goodbye.
Offline, free.      python phase2/name_guard_test.py
Cases are the real slips from the tool evals (2026-12-11/12)."""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "phase1"), str(ROOT / "phase2")]
sys.stdout.reconfigure(encoding="utf-8")

from languages import get_language  # noqa: E402
from name_guard import NameGuard, learn_name, spoken_without_name  # noqa: E402

passed = failed = 0


def check(label, got, want):
    global passed, failed
    ok = got == want
    passed, failed = passed + ok, failed + (not ok)
    print(f"{'✅' if ok else '❌'} {label}" + ("" if ok else f"\n     got:  {got!r}\n     want: {want!r}"))


en, hi = get_language("en"), get_language("hi")
GREET = "Hi, thanks for calling Saffron Lane! I'm Sneha. For verification, can I know your name, please?"


def chat(*turns):
    """Alternating messages starting with the greeting (assistant)."""
    return [{"role": "assistant", "content": GREET}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]


START = chat("Shashank.", "Thanks, Shashank! How can I help you today?")

print("— learning the name —")
check("from 'Shashank.' + 'Thanks, Shashank!'", learn_name(START), ["shashank"])
check("from 'Hi, my name is Shashank Rao'",
      learn_name(chat("Hi, my name is Shashank Rao.", "Hi Shashank, thanks! How can I help?")),
      ["shashank"])
check("not yet: before the thank-you", learn_name(chat("Shashank.")), [])
check("never from other words: order talk before the name",
      learn_name([{"role": "assistant", "content": "Hello! How can I help?"},
                  {"role": "user", "content": "My order is late."},
                  {"role": "assistant", "content": "Sorry your order is late! What's the order number?"}]),
      [])
check("Hindi, same script on both sides",
      learn_name([{"role": "assistant", "content": "कृपया अपना नाम बताइए?"},
                  {"role": "user", "content": "शशांक"},
                  {"role": "assistant", "content": "धन्यवाद, शशांक जी! बताइए, क्या मदद करूँ?"}]),
      ["शशांक"])

print("— what she says (the eval's real slips) —")
for reply, want in [
        ("Ah, I see. Earrings can't be returned or exchanged, Shashank.",
         "Ah, I see. Earrings can't be returned or exchanged."),
        ("I'm really sorry about the delay, Shashank. Let me check the details.",
         "I'm really sorry about the delay. Let me check the details."),
        ("I've already opened that ticket for you, Shashank! Is there anything else?",
         "I've already opened that ticket for you! Is there anything else?"),
        ("Sure Shashank, I can check that.", "Sure, I can check that."),
        ("Shashank, your order is on the way.", "your order is on the way."),
        ("Okay, Shashank ji, one moment.", "Okay, one moment."),
        ("Your order is on the way.", "Your order is on the way.")]:          # untouched
    check(f"{reply[:45]!r}", spoken_without_name(reply, START, en.closing_phrases), want)

print("— when the name is allowed —")
check("the thank-you itself (name not learned yet)",
      spoken_without_name("Thanks, Shashank! How can I help?", chat("Shashank."), en.closing_phrases),
      "Thanks, Shashank! How can I help?")
bye = START + [{"role": "user", "content": "Okay, thank you, bye."}]
check("the goodbye after 'thank you, bye'",
      spoken_without_name("You're welcome, Shashank! Have a great day.", bye, en.closing_phrases),
      "You're welcome, Shashank! Have a great day.")
check("a word that merely CONTAINS the name is safe",
      spoken_without_name("Ask Shashanka about it.", START, en.closing_phrases),
      "Ask Shashanka about it.")
hi_chat = [{"role": "assistant", "content": "कृपया अपना नाम बताइए?"},
           {"role": "user", "content": "शशांक"},
           {"role": "assistant", "content": "धन्यवाद, शशांक जी! बताइए, क्या मदद करूँ?"},
           {"role": "user", "content": "मेरा ऑर्डर कहाँ है?"}]
check("Hindi: 'माफ़ कीजिए शशांक जी, ...'",
      spoken_without_name("माफ़ कीजिए शशांक जी, आपका ऑर्डर लेट है।", hi_chat, hi.closing_phrases),
      "माफ़ कीजिए, आपका ऑर्डर लेट है।")


class Ctx:
    messages = START


async def transform_check():
    guard = NameGuard(en.closing_phrases)
    check("no context yet -> untouched", await guard.transform("Sure, Shashank. ", None), "Sure, Shashank. ")
    guard.context = Ctx()
    check("TTS transform keeps the trailing space", await guard.transform("Sure, Shashank. ", None), "Sure. ")

asyncio.run(transform_check())
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
