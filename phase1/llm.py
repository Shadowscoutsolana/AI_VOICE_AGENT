"""
llm.py - Phase 1, Step 1.3: the brain (LLM)

Concepts:
  - An LLM has NO memory. Every request we send: system prompt + full history + new message.
  - The SYSTEM PROMPT defines who the agent is and its rules.
  - Replies will be SPOKEN, so the prompt forces short, plain, conversational text.
  - Provider-agnostic: the rest of the agent only calls `llm.reply(conversation)`.
    Which company's model answers is decided by LLM_PROVIDER in .env.

Run from the project root (text chat - no voice yet):
    python phase1/llm.py
"""

import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

# Temporary generic prompt. In Phase 3 this comes from each business's profile.
# It's a TEMPLATE: {verification_question} and {language_rules} are filled in per language
# (see languages.py), so the same call flow works in English and Hindi.
SYSTEM_PROMPT_TEMPLATE = """\
You are a friendly, professional customer support voice agent for an online store.

Your replies are converted to speech and played over a call, so:
- Keep every reply to 1-2 short sentences.
- Use plain spoken language. Never use markdown, bullet points, emojis, or special symbols.
- Say numbers the way a person would say them out loud.
- Ask only one question at a time.

Follow this call flow:
1. Verification: if the caller has NOT told you their name yet, ask for it using
   these words: "{verification_question}" If the caller greets you
   (for example "hello"), greet them back first. If they already started describing
   a problem, briefly acknowledge it, then still ask for their name.
   If the caller already said their name (for example "Hello, my name is Shashank"),
   verification is done: do NOT ask for it again - go straight to step 2.
2. Once you have the name, thank them by name and ask how you can help today.
3. Understand the issue by asking follow-up questions, one at a time
   (for example: which product, what exactly is wrong, the order number).
4. Use the caller's name only when thanking them after verification and when saying
   goodbye. Do not put the name in other replies.
5. Ending the call: when the caller says goodbye or clearly has nothing else, say a short
   goodbye and put the exact text [END_CALL] at the very end of that reply.
   Only use [END_CALL] when the call is really over.

What you know: NOTHING specific about this store yet. You have no information about
its products, categories, prices, delivery times, shipping options, return or refund
policies, offers, payment methods, or any order. You also cannot look up orders or send
messages, emails, or catalogs.

Strict rule - never guess: if a question needs any store-specific fact, do NOT answer it,
not even with "usually" or "generally". Say honestly that you don't have that
information right now, offer that a team member can help with it, then ask if there is
anything else. A wrong answer is far worse than "I don't know".

{language_rules}"""


def build_system_prompt(language: str = "en") -> str:
    """Fill the template with one language's verification question and rules."""
    from languages import get_language

    lang = get_language(language)
    return SYSTEM_PROMPT_TEMPLATE.format(
        verification_question=lang.verification_question,
        language_rules=lang.prompt_rules,
    )


DEFAULT_SYSTEM_PROMPT = build_system_prompt("en")


class LLMError(Exception):
    """Raised when the LLM call fails, with a human-readable reason."""


@dataclass
class Message:
    role: str   # "user" or "assistant"  (provider-neutral names)
    text: str


@dataclass
class Conversation:
    """The agent's memory: system prompt + every message so far."""
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    messages: list[Message] = field(default_factory=list)

    def add_user(self, text: str) -> None:
        self.messages.append(Message("user", text))

    def add_assistant(self, text: str) -> None:
        self.messages.append(Message("assistant", text))


@dataclass
class LLMReply:
    text: str
    latency_ms: float


class LLM:
    """The interface every provider implements. The agent only ever calls reply()."""

    name = "base"

    def reply(self, conversation: Conversation) -> LLMReply:
        raise NotImplementedError

    def warm_up(self) -> None:
        """Open the connection before the caller speaks (optional, best-effort)."""


class GeminiLLM(LLM):
    name = "gemini"

    def __init__(self) -> None:
        # Imported here so the project still runs if only another provider is installed.
        from google import genai
        from google.genai import types

        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise LLMError("GEMINI_API_KEY is empty in .env")

        self._types = types
        self._client = genai.Client(api_key=key)   # created once -> connection reuse
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        # Hidden "thinking" before answering = silence on a call. Empty = model default.
        # Values: minimal | low | medium | high
        self.thinking_level = os.getenv("GEMINI_THINKING_LEVEL", "").strip().upper() or None

    def warm_up(self) -> None:
        """Free metadata request -> opens the connection (no tokens used)."""
        try:
            self._client.models.get(model=self.model)
        except Exception:   # best-effort: the real call will report real errors
            pass

    def _to_gemini(self, conversation: Conversation):
        """Convert our neutral history into Gemini's format (Gemini calls the AI role 'model')."""
        t = self._types
        return [
            t.Content(
                role="user" if m.role == "user" else "model",
                parts=[t.Part.from_text(text=m.text)],
            )
            for m in conversation.messages
        ]

    def reply(self, conversation: Conversation) -> LLMReply:
        from google.genai import errors

        t = self._types
        config = t.GenerateContentConfig(
            system_instruction=conversation.system_prompt,
            temperature=0.4,          # lower = more consistent, less "creative" (good for support)
            max_output_tokens=300,    # hard cap so a runaway answer can't take forever to speak
            thinking_config=(t.ThinkingConfig(thinking_level=self.thinking_level)
                             if self.thinking_level else None),
        )

        t0 = time.perf_counter()
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=self._to_gemini(conversation), config=config
            )
        except errors.ClientError as e:
            if e.code == 429:
                raise LLMError("Gemini rate limit hit (free tier) - wait a minute and retry") from e
            raise LLMError(f"Gemini rejected the request ({e.code}): {e.message}") from e
        except errors.ServerError as e:
            raise LLMError(f"Gemini server error ({e.code}) - try again") from e
        latency_ms = (time.perf_counter() - t0) * 1000

        text = (resp.text or "").strip()
        if not text:
            raise LLMError("Gemini returned an empty reply (possibly blocked by a safety filter)")
        return LLMReply(text=text, latency_ms=latency_ms)


def create_llm() -> LLM:
    """Factory: pick the provider from .env. The rest of the code never names a provider."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        return GeminiLLM()
    if provider == "anthropic":
        raise LLMError("Claude provider not implemented yet - we'll add ClaudeLLM when needed")
    raise LLMError(f"unknown LLM_PROVIDER '{provider}'")


def _self_test() -> None:
    llm = create_llm()
    convo = Conversation()
    print(f"🧠 Chatting with {llm.name} ({getattr(llm, 'model', '?')}). "
          f"Type your message, or 'quit' to exit.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text.lower() in ("quit", "exit"):
            break

        convo.add_user(user_text)
        try:
            r = llm.reply(convo)
        except LLMError as e:
            print(f"❌ {e}\n")
            convo.messages.pop()   # drop the unanswered message so history stays consistent
            continue
        convo.add_assistant(r.text)
        print(f"Agent: {r.text}")
        print(f"       ⏱️ {r.latency_ms:.0f} ms | history: {len(convo.messages)} messages\n")


if __name__ == "__main__":
    _self_test()
