"""pipeline_tool_test.py - Phase 4, step 4.3: the tools inside REAL Pipecat, for free.

    python phase4/pipeline_tool_test.py

The same processors as a live call - user aggregator, 📚 retriever, 🧠 hedged Gemini
with the tools registered, 🔧 KnowledgeForToolRounds, assistant aggregator - but the
caller's turns go in as TEXT and nothing is spoken (no Deepgram, no Sarvam: ₹0).
The filler is 0.8 s of silence instead of the cached voice phrase.

What it checks, per scripted call:
  * the right tool ran, and the order DB really changed (cancel)
  * EVERY Gemini round got [STORE INFO] - including round 2, which Pipecat starts
    from below the LLM (the reason KnowledgeForToolRounds exists)
  * the filler went out AFTER the tool result (so round 2 runs while it plays),
    and at most once per caller turn
  * the tool call + result ended up in the conversation memory
  * no LEAKED internal text in a reply ("_thought", "id:call_..." - see hedged_llm.py)

    python phase4/pipeline_tool_test.py --repeat 3     # run every script 3 times
Uses a fresh copy of the demo orders in .tmp/.
"""

import argparse
import asyncio
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("phase1", "phase2", "phase3", "phase4"):
    sys.path.insert(0, str(ROOT / sub))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

from loguru import logger  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    EndFrame, FunctionCallResultFrame, LLMContextFrame, LLMFullResponseEndFrame,
    LLMFullResponseStartFrame, LLMMessagesAppendFrame, LLMTextFrame, OutputAudioRawFrame)
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import WorkerRunner  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.services.google.llm import GoogleLLMSettings  # noqa: E402

from business import load_business  # noqa: E402
from hedged_llm import HedgedGoogleLLMService  # noqa: E402
from knowledge_base import KnowledgeBase  # noqa: E402
from languages import get_language  # noqa: E402
from llm import build_system_prompt  # noqa: E402
from retriever import KnowledgeRetriever  # noqa: E402
from tool_chat import fresh_store  # noqa: E402
from tool_pipeline import KnowledgeForToolRounds, ToolFiller, register_order_tools, tools_schema  # noqa: E402

RATE = 16000
FAKE_FILLER = bytes(int(RATE * 0.8) * 2)                 # 0.8 s of silence, 16-bit mono


class Spy(FrameProcessor):
    """Between the LLM and KnowledgeForToolRounds: sees round-2 context frames on their
    way UP into the LLM (after the knowledge was re-attached)."""

    def __init__(self, log):
        super().__init__()
        self.log = log

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.UPSTREAM:
            self.log.append(("round2_context", has_store_info(frame.context)))
        await self.push_frame(frame, direction)


class Probe(FrameProcessor):
    """Before the assistant aggregator: what comes out of the LLM, in order, with times."""

    def __init__(self, log, done: asyncio.Event):
        super().__init__()
        self.log, self.done, self.text = log, done, ""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            now = time.perf_counter()
            if isinstance(frame, LLMFullResponseStartFrame):
                self.text = ""
            elif isinstance(frame, LLMTextFrame):
                if not self.text:
                    self.log.append(("first_text", now))
                self.text += frame.text
            elif isinstance(frame, FunctionCallResultFrame):
                self.log.append(("tool_result", now))
            elif isinstance(frame, OutputAudioRawFrame):
                self.log.append(("filler", now))
            elif isinstance(frame, LLMFullResponseEndFrame) and self.text.strip():
                self.log.append(("reply", self.text.strip()))
                self.done.set()
        await self.push_frame(frame, direction)


class FirstRoundSpy(FrameProcessor):
    """Between the retriever and the LLM: did round 1 get STORE INFO?"""

    def __init__(self, log):
        super().__init__()
        self.log = log

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            self.log.append(("round1_context", has_store_info(frame.context)))
        await self.push_frame(frame, direction)


LEAK = re.compile(r"^[^A-Za-z\u0900-\u097F]|_[a-z]+|call_|thought|\bid:|\n", re.I)


def has_store_info(context: LLMContext) -> bool:
    for m in reversed(context.messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content", "")).startswith("[STORE INFO")
    return False


SCRIPTS = [
    ("look up, then cancel a shipped order", ["Shashank.", "Where is my order 41283095?",
                                              "Okay. Can I cancel it?"],
     {"check_order_status"}, None),
    ("cancel after confirming", ["Shashank.", "I want to cancel order 52710468.",
                                 "Yes, please cancel it. The last four digits are 0 1 0 1."],
     {"check_order_status", "cancel_order"}, ("52710468", "cancelled")),
    # Phase 6: hand-off to a person - saved as a callback request
    ("callback from a person", ["Shashank.", "I'd like a person from your team to call me.",
                                "My mobile number is 98765 43210."],
     {"request_callback"}, None),
]


async def run_script(business, kb, lang, said):
    store = fresh_store(business)
    greeting = lang.greeting.format(agent_name=business.agent_name, business_name=business.name)
    context = LLMContext(messages=[{"role": "assistant", "content": greeting}], tools=tools_schema())
    pair = LLMContextAggregatorPair(context)
    llm = HedgedGoogleLLMService(
        api_key=os.environ["GEMINI_API_KEY"],
        settings=GoogleLLMSettings(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            system_instruction=build_system_prompt(lang.code, business.agent_name, business.name,
                                                   business.description, knowledge=True, tools=True),
            temperature=0.4, max_tokens=300))
    filler = ToolFiller(context, lang, make_audio=lambda *a: (FAKE_FILLER, False), sample_rate=RATE)
    register_order_tools(llm, store, filler)
    retriever = KnowledgeRetriever(lambda: kb, business.name, verbose=False)
    log, done = [], asyncio.Event()
    pipeline = Pipeline([pair.user(), retriever, FirstRoundSpy(log), llm, Spy(log),
                         KnowledgeForToolRounds(retriever), Probe(log, done), pair.assistant()])
    worker = PipelineWorker(pipeline, params=PipelineParams())
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())

    turns = []
    for text in said:
        log.clear()
        done.clear()
        t0 = time.perf_counter()
        await worker.queue_frames([LLMMessagesAppendFrame(
            messages=[{"role": "user", "content": text}], run_llm=True)])
        await asyncio.wait_for(done.wait(), 40)
        await asyncio.sleep(0.3)                       # let the aggregator store the reply
        turns.append((text, list(log), t0))
    await worker.queue_frames([EndFrame()])
    await run
    return turns, context, store, filler


async def main():
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    business = load_business()
    lang = get_language("en")
    kb = KnowledgeBase(business)
    kb.sync()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=1)
    repeat = parser.parse_args().repeat
    passed = 0
    for run_no, (name, said, want_tools, want_db) in enumerate(SCRIPTS * repeat):
        if run_no:
            await asyncio.sleep(6)                 # free tier: 15 requests per minute
        print(f"\n▶ {name}")
        turns, context, store, filler = await run_script(business, kb, lang, said)
        problems = []
        for text, log, t0 in turns:
            ev = [e[0] for e in log]
            reply = next((e[1] for e in log if e[0] == "reply"), "")
            print(f"   caller: {text}\n   Sneha:  {reply}")
            if LEAK.search(reply):
                problems.append(f"'{text}': LEAKED internal text in the reply: {reply[:60]!r}")
            r1 = [ok for kind, ok in log if kind == "round1_context"]
            r2 = [ok for kind, ok in log if kind == "round2_context"]
            line = f"      rounds: 1{' + ' + str(len(r2)) if r2 else ''}"
            if "tool_result" in ev:
                t_res = next(e[1] for e in log if e[0] == "tool_result")
                t_text = next((e[1] for e in log if e[0] == "first_text"), t_res)
                line += (f" | tool result at {t_res - t0:.2f} s, first words of the answer at "
                         f"{t_text - t0:.2f} s (+{t_text - t_res:.2f} s = round 2)")
                if "filler" not in ev:
                    problems.append(f"'{text}': no filler")
                elif ev.index("filler") < ev.index("tool_result"):
                    problems.append(f"'{text}': filler BEFORE the tool result")
                if ev.count("filler") > 1:
                    problems.append(f"'{text}': {ev.count('filler')} fillers in one turn")
            print(line)
            if r1 and not all(r1):
                problems.append(f"'{text}': round 1 without STORE INFO")
            if r2 and not all(r2):
                problems.append(f"'{text}': round 2 WITHOUT STORE INFO")
        # The memory: tool calls + results must be in the real context (not only in copies).
        roles = [m.get("role") if isinstance(m, dict) else type(m).__name__ for m in context.messages]
        called = {tc["function"]["name"] for m in context.messages if isinstance(m, dict)
                  for tc in m.get("tool_calls", []) or []}
        print(f"   memory: {len(roles)} messages - {' '.join(str(r) for r in roles)}")
        print(f"   fillers played: {filler.played}")
        if not want_tools <= called:
            problems.append(f"tools called {sorted(called)}, wanted {sorted(want_tools)}")
        if "tool" not in roles:
            problems.append("no tool result in the conversation memory")
        if any("[STORE INFO" in str(m.get("content", "")) for m in context.messages if isinstance(m, dict)):
            problems.append("STORE INFO leaked into the real memory")
        if want_db:
            number, status = want_db
            got = store.check_order_status(number).get("status")
            if got != status:
                problems.append(f"DB: {number} is {got}, wanted {status}")
            else:
                print(f"   DB: {number} is now {got} ✔")
        passed += not problems
        print("   ✅ pass" if not problems else "   ❌ FAIL" + "".join(f"\n      ⚠ {p}" for p in problems))
    print(f"\n📊 {passed}/{len(SCRIPTS) * repeat} passed")


if __name__ == "__main__":
    asyncio.run(main())
