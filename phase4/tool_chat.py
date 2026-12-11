"""tool_chat.py - Phase 4, step 4.2: Sneha with tools, in TEXT (no voice, no credits).

    python phase4/tool_chat.py              # type as the caller, English
    python phase4/tool_chat.py --language hi

Each caller message goes through the same steps as a live call:
  1. search the store's documents (Phase 3 RAG) -> [STORE INFO] on this message only
  2. Gemini gets the conversation + the tool list
  3. if Gemini answers with function call(s): run them on the order DB, send the results
     back, and ask Gemini again - until it answers with text (max MAX_ROUNDS)
Everything is timed, so we can see what a tool call costs on a phone call.

It works on a COPY of the order DB (.tmp/), so test cancellations don't touch the real one.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "phase1"), str(ROOT / "phase3"), str(ROOT / "phase4")]

from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

from google import genai  # noqa: E402
from google.genai import errors, types  # noqa: E402

from llm import build_system_prompt  # noqa: E402
from orders import OrderStore  # noqa: E402
from retriever import find_sections, format_knowledge  # noqa: E402
from tools import run_tool, short_result, to_gemini  # noqa: E402

MAX_ROUNDS = 4          # LLM calls per caller turn; a loop of tool calls stops here


@dataclass
class ToolCall:
    name: str
    args: dict
    result: dict
    ms: float


@dataclass
class Turn:
    reply: str                                  # everything Sneha says this turn
    calls: list[ToolCall] = field(default_factory=list)
    said_before_tool: str = ""                  # text in the SAME response as a call
    llm_ms: list[float] = field(default_factory=list)
    search_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.search_ms + sum(self.llm_ms) + sum(c.ms for c in self.calls)


def _text(content) -> str:
    return " ".join(p.text.strip() for p in (content.parts or [])
                    if p.text and not p.thought).strip()


class ToolChat:
    def __init__(self, business, kb, store: OrderStore, language: str = "en"):
        self.business, self.kb, self.store = business, kb, store
        self.system = build_system_prompt(language, business.agent_name, business.name,
                                          business.description, knowledge=True, tools=True)
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        level = os.getenv("GEMINI_THINKING_LEVEL", "").strip().upper() or None
        self.config = types.GenerateContentConfig(
            system_instruction=self.system, temperature=0.4, max_output_tokens=300,
            tools=[to_gemini()],
            # We run the tools ourselves (timed, logged) - don't let the SDK do it.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_level=level) if level else None)
        self.history: list[types.Content] = []   # what Gemini sees (incl. tool calls/results)
        self.plain: list[dict] = []              # text-only copy, for the document search
        self.call_state: dict = {}               # Phase 6: wrong-digit counter, per call
        self.last_hits = []

    def say_first(self, text: str) -> None:
        """Put Sneha's greeting (or any scripted line) into the history."""
        self.history.append(types.Content(role="model", parts=[types.Part(text=text)]))
        self.plain.append({"role": "assistant", "content": text})

    def _generate(self, contents):
        for attempt in range(8):                  # free tier: 429 / 503 happen - back off
            try:
                return self.client.models.generate_content(
                    model=self.model, contents=contents, config=self.config)
            except (errors.ServerError, errors.ClientError) as e:
                if isinstance(e, errors.ClientError) and e.code != 429 or attempt == 7:
                    raise
                time.sleep(4 + 3 * attempt)

    def turn(self, caller_text: str) -> Turn:
        t0 = time.perf_counter()
        self.plain.append({"role": "user", "content": caller_text})
        hits = find_sections(self.kb, self.plain, previous=self.last_hits)
        self.last_hits = hits
        knowledge = format_knowledge(self.business.name, hits)
        turn = Turn(reply="", search_ms=(time.perf_counter() - t0) * 1000)

        # STORE INFO goes on the copy only; the history keeps what the caller really said.
        user_plain = types.Content(role="user", parts=[types.Part(text=caller_text)])
        user_with_info = types.Content(role="user", parts=[types.Part(
            text=f"{knowledge}\n\nCaller said: {caller_text}")])
        added: list[types.Content] = []           # model/tool contents from this turn
        spoken: list[str] = []

        for _ in range(MAX_ROUNDS):
            t = time.perf_counter()
            resp = self._generate(self.history + [user_with_info] + added)
            turn.llm_ms.append((time.perf_counter() - t) * 1000)
            content = resp.candidates[0].content if resp.candidates else None
            if content is None or not content.parts:
                break
            # Keep the model's content AS-IS: Gemini 3 attaches "thought signatures" to
            # function calls and expects them back in the next request.
            added.append(content)
            text = _text(content)
            calls = [p.function_call for p in content.parts if p.function_call]
            if text:
                spoken.append(text)
                if calls:
                    turn.said_before_tool = text
            if not calls:
                break
            parts = []
            for fc in calls:
                t = time.perf_counter()
                result = run_tool(self.store, fc.name, dict(fc.args or {}), self.plain,
                                  self.call_state)
                turn.calls.append(ToolCall(fc.name, dict(fc.args or {}), result,
                                           (time.perf_counter() - t) * 1000))
                parts.append(types.Part.from_function_response(name=fc.name, response=result))
            added.append(types.Content(role="user", parts=parts))

        turn.reply = " ".join(spoken).strip()
        self.history += [user_plain] + added
        self.plain.append({"role": "assistant", "content": turn.reply})
        return turn


def describe(turn: Turn) -> list[str]:
    """Readable lines: tool calls, then timing."""
    lines = []
    for c in turn.calls:
        args = ", ".join(f"{k}={v!r}" for k, v in c.args.items())
        lines.append(f"🔧 {c.name}({args}) -> {short_result(c.result)}  [{c.ms:.1f} ms]")
    llm = " + ".join(f"{ms:.0f}" for ms in turn.llm_ms)
    lines.append(f"⏱  search {turn.search_ms:.0f} ms | Gemini {llm} ms | total {turn.total_ms:.0f} ms"
                 + (f" | said before tool: \"{turn.said_before_tool}\"" if turn.said_before_tool else ""))
    return lines


def fresh_store(business) -> OrderStore:
    """A freshly seeded copy of the business's demo orders in .tmp/."""
    from seed_orders import seed
    path = ROOT / ".tmp" / f"orders_{business.id}_test.db"
    seed(path)
    return OrderStore(path)


def main():
    from business import load_business
    from knowledge_base import KnowledgeBase
    from languages import get_language

    parser = argparse.ArgumentParser(description="Chat with Sneha + tools, in text")
    parser.add_argument("--language", default="en")
    parser.add_argument("--business")
    parser.add_argument("--debug", action="store_true", help="print full tool results")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    business = load_business(args.business)
    kb = KnowledgeBase(business)
    kb.sync()
    chat = ToolChat(business, kb, fresh_store(business), args.language)
    greeting = get_language(args.language).greeting.format(
        agent_name=business.agent_name, business_name=business.name)
    chat.say_first(greeting)
    print(f"💬 {business.name} + tools ({chat.model}) - fresh test copy of the orders DB. "
          f"Ctrl+C to quit.\n\n{business.agent_name}: {greeting}")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        turn = chat.turn(text)
        for line in describe(turn):
            print("   " + line)
        if args.debug:
            for c in turn.calls:
                print("   " + json.dumps(c.result, ensure_ascii=False))
        print(f"{business.agent_name}: {turn.reply or '(no text!)'}")


if __name__ == "__main__":
    main()
