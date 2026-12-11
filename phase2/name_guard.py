"""name_guard.py - Phase 4.4: Sneha says the caller's name only twice - in code, not hope.

The prompt says: use the caller's name exactly twice - when thanking them for it, and
in the goodbye. Gemini still slipped it in about once every 10 replies ("Earrings can't
be returned, Shashank.", "I'm sorry about the delay, Shashank."), in every eval run since
Phase 3. A prompt can't make that 100%, so this filter removes the name from what she
SAYS (the transcript keeps Gemini's original text):

  1. LEARN the name: the caller's answer to the name question ("...can I know your
     name?") + Sneha's next reply ("Thanks, Shashank!") -> the word in BOTH = the name.
     Learned only from that exchange, so "order" or "lamp" can never be taken for a name.
  2. Until it's learned, nothing is removed (that reply IS the thank-you).
  3. After that, it's removed - unless the caller is closing the call ("thanks, bye"):
     the goodbye may say it.

If it can't learn the name (e.g. Hindi STT wrote "शशांक" but Gemini wrote "Shashank"),
it removes nothing - it fails safe.
"""

import re

from interruptions import _words

NAME_QUESTION_WORDS = ("name", "नाम")
# Words both sides may share that are NOT names ("Hi, I'm Shashank" / "Hi Shashank!")
NOT_NAMES = frozenset(
    "hi hello hey my name is i'm im i am this it's its yes yeah okay ok thanks thank you sir "
    "madam ma'am ji the and please sure here".split()
    + ["नमस्ते", "हेलो", "हैलो", "मेरा", "नाम", "है", "जी", "हाँ", "हां", "धन्यवाद", "मैं"])
# Devanagari vowel signs aren't \w in Python. The range skips U+0964/0965 - the Hindi full
# stops "।" "॥": Phase 6 eval, "ज़रूर, Shashank।" kept the name ("Shashank।" looked like one word).
_LETTER = r"[\wऀ-ॣ०-ॿ]"
_HONORIFIC = r"(?:\s+ji|\s*जी)?"


def _text(msg) -> str:
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def learn_name(messages) -> list[str]:
    """The caller's name words, from the name question exchange. [] if not known yet."""
    chat = [(m.get("role"), _text(m)) for m in messages
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and _text(m).strip()]
    for i in range(len(chat) - 2):
        (r1, asked), (r2, answer), (r3, thanks) = chat[i], chat[i + 1], chat[i + 2]
        if (r1, r2, r3) != ("assistant", "user", "assistant"):
            continue
        if not any(w in asked.lower() for w in NAME_QUESTION_WORDS):
            continue
        said_back = set(_words(thanks))
        name = [w for w in _words(answer)
                if w in said_back and w not in NOT_NAMES and len(w) >= 2 and not w.isdigit()]
        if name:
            return name
    return []


def remove_name(text: str, name: list[str]) -> str:
    """'Earrings can't be returned, Shashank.' -> 'Earrings can't be returned.'"""
    for word in name:
        n = rf"(?<!{_LETTER}){re.escape(word)}(?!{_LETTER}){_HONORIFIC}"
        text = re.sub(rf"\s*,\s*{n}", "", text, flags=re.IGNORECASE)     # "..., Shashank"
        text = re.sub(rf"(\S)\s+{n}\s*,\s*", r"\1, ", text, flags=re.IGNORECASE)  # "Sure Shashank, I"
        text = re.sub(rf"{n}\s*,\s*", "", text, flags=re.IGNORECASE)     # "Shashank, your..."
        text = re.sub(rf"\s*{n}", "", text, flags=re.IGNORECASE)         # "Sure Shashank"
    text = re.sub(r"\s+([,.!?।])", r"\1", text)                          # "delay ." -> "delay."
    text = re.sub(r",\s*([.!?।])", r"\1", text)                          # "you,!" -> "you!"
    return text.strip()


def spoken_without_name(reply: str, messages, closing_phrases: tuple[str, ...]) -> str:
    """What Sneha should SAY. messages = the conversation BEFORE this reply."""
    name = learn_name(messages)
    if not name:
        return reply                                      # not learned yet: the thank-you
    last_user = next((_text(m) for m in reversed(messages)
                      if isinstance(m, dict) and m.get("role") == "user" and _text(m).strip()), "")
    if any(p in last_user.lower() for p in closing_phrases):
        return reply                                      # goodbye: the name is welcome
    return remove_name(reply, name)


class NameGuard:
    """A TTS text transform. The context is set after the pipeline is built."""

    def __init__(self, closing_phrases: tuple[str, ...]):
        self._closing = tuple(p.lower() for p in closing_phrases)
        self.context = None

    async def transform(self, text: str, _text_type) -> str:
        if self.context is None:
            return text
        spoken = spoken_without_name(text, self.context.messages, self._closing)
        if spoken != text:
            print(f"🔇  name removed: \"{text.strip()}\" -> \"{spoken}\"", flush=True)
        # Pipecat sends sentence pieces: keep the trailing space it may rely on
        return spoken + (" " if text.endswith(" ") and spoken else "")
