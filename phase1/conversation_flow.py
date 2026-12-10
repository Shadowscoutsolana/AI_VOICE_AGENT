"""
conversation_flow.py - Phase 1, Step 1.3b: call flow & silence handling

Key idea:  the LLM decides WHAT to say, the code decides WHEN to speak.
  - The LLM can't notice silence: it only runs when we call it, it has no clock.
  - So a timer in our code watches for silence and speaks fixed phrases
    (instant, always correct, no LLM wait).

The CallSession doesn't know whether it's text or voice. It is given two functions:
  listen(timeout) -> str | None    (None = caller said nothing within `timeout` seconds)
  speak(text)     -> None
Text mode (now):   listen = keyboard with timeout,  speak = print
Voice mode (1.5):  listen = mic + Deepgram,         speak = Cartesia + speaker
Same flow logic, different "ears and mouth". This is called dependency injection.

Run from the project root (text mode):
    python phase1/conversation_flow.py
"""

import os
import sys
import time
from typing import Callable

from dotenv import load_dotenv

from languages import get_language
from llm import AGENT_NAME, GENERIC_BUSINESS_NAME, Conversation, LLMError, build_system_prompt, create_llm

load_dotenv()

# Language used when the platform doesn't send one.
DEFAULT_LANGUAGE = os.getenv("DEFAULT_LANGUAGE", "en")

# Two different waits, like real call centers:
#   GREETING_TIMEOUT: start of call - has the caller said anything yet?  (short)
#   REPLY_TIMEOUT:    after the agent spoke - caller needs time to think/answer (longer)
GREETING_TIMEOUT = float(os.getenv("GREETING_TIMEOUT_SECONDS", "5"))
REPLY_TIMEOUT = float(os.getenv("REPLY_TIMEOUT_SECONDS", "10"))
MAX_SILENCE_PROMPTS = int(os.getenv("MAX_SILENCE_PROMPTS", "2"))

# Fixed phrases (greeting, "still there?", ...) are spoken by code, not the LLM ->
# zero latency, always on-script. They live in languages.py, one set per language.

# The LLM can only produce text, so it signals "hang up" by adding this marker.
# The code strips it before speaking (the caller never hears it) and ends the call.
# Phase 4 replaces this with a proper tool call: end_call().
END_CALL_MARKER = "[END_CALL]"

Listen = Callable[[float], "str | None"]
Speak = Callable[[str], None]


class CallSession:
    def __init__(self, listen: Listen, speak: Speak, language: str = DEFAULT_LANGUAGE) -> None:
        self.listen = listen
        self.speak = speak
        self.lang = get_language(language)       # chosen by the platform before the call
        self.llm = create_llm()
        self.convo = Conversation(system_prompt=build_system_prompt(self.lang.code))
        self.silence_prompts = 0   # consecutive silent timeouts

    def _say_fixed(self, text: str) -> None:
        """Speak a scripted line AND record it, so the LLM knows it was said."""
        self.convo.add_assistant(text)
        self.speak(text)

    def _agent_has_spoken(self) -> bool:
        return any(m.role == "assistant" for m in self.convo.messages)

    def _current_timeout(self) -> float:
        """Short wait before the first greeting, longer wait once the agent has asked something."""
        return REPLY_TIMEOUT if self._agent_has_spoken() else GREETING_TIMEOUT

    def _handle_silence(self) -> bool:
        """Caller said nothing. Returns False when the call should end."""
        if not self._agent_has_spoken():
            # Start of call: caller is waiting for us -> greet + ask for name.
            self._say_fixed(self.lang.greeting.format(
                agent_name=AGENT_NAME, business_name=GENERIC_BUSINESS_NAME))
            return True

        self.silence_prompts += 1
        if self.silence_prompts > MAX_SILENCE_PROMPTS:
            self._say_fixed(self.lang.goodbye_silent)
            return False
        self._say_fixed(self.lang.still_there)
        return True

    def _handle_speech(self, text: str) -> bool:
        """Caller said something -> ask the LLM what to reply. Returns False to end the call."""
        self.silence_prompts = 0                 # they're here, reset the counter
        self.convo.add_user(text)
        try:
            r = self.llm.reply(self.convo)
        except LLMError as e:
            print(f"   [LLM error: {e}]")
            self.speak(self.lang.error_fallback)  # never leave the caller in silence
            return True

        wants_to_end = END_CALL_MARKER in r.text
        reply = r.text.replace(END_CALL_MARKER, "").strip()   # caller must never hear the marker
        self.convo.add_assistant(reply)
        self.speak(reply)
        print(f"   [⏱️ LLM {r.latency_ms:.0f} ms{' | 📴 agent ended the call' if wants_to_end else ''}]")
        return not wants_to_end

    def run(self) -> None:
        """The main loop: listen -> (silence | speech) -> respond -> repeat."""
        while True:
            heard = self.listen(self._current_timeout())
            if heard is None:
                if not self._handle_silence():
                    break
            elif heard.lower() in ("quit", "exit"):
                break
            elif not self._handle_speech(heard):
                break
        print("📞 Call ended.")


# ---------------- Text-mode "ears and mouth" ----------------

def keyboard_listen(timeout: float) -> "str | None":
    """
    Text version of 'listening'. Silence = no key pressed for `timeout` seconds.
    Once you START typing, we wait until you press Enter - just like voice
    detection notices speech has started and waits for you to finish.
    """
    print("You: ", end="", flush=True)
    if sys.platform == "win32":
        import msvcrt
        deadline = time.monotonic() + timeout
        while not msvcrt.kbhit():               # has any key been pressed?
            if time.monotonic() > deadline:
                print("(silence)")
                return None
            time.sleep(0.05)
        text = input().strip()                  # typing started -> read the full line
    else:
        import select
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            print("(silence)")
            return None
        text = sys.stdin.readline().strip()
    return text or None                         # just pressing Enter counts as silence


def print_speak(text: str) -> None:
    print(f"Agent: {text}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Text-mode call (keyboard instead of voice).")
    p.add_argument("--language", default=DEFAULT_LANGUAGE, help="en or hi")
    args = p.parse_args()

    print(f"📞 Call connected (text mode, {get_language(args.language).name}). "
          f"Waits: {GREETING_TIMEOUT:.0f}s before greeting, {REPLY_TIMEOUT:.0f}s for your replies, "
          f"max {MAX_SILENCE_PROMPTS} 'are you there' prompts. Type 'quit' to hang up.\n")
    CallSession(listen=keyboard_listen, speak=print_speak, language=args.language).run()
