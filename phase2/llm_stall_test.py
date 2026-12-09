"""
llm_stall_test.py - Phase 2: how often does the LLM stall, and what fixes it?

On a call, what matters is TIME TO FIRST WORD (TTFT): the moment the first word
arrives, Cartesia can start speaking. In live tests Gemini usually answered in
~0.5-1 s, but sometimes took 5-14 s - the caller hears dead silence.

What we learned (2026-12-10): ~30% of free-tier requests get stuck in a queue,
at RANDOM, while a request that isn't stuck answers in < 1 s. So the cure is to
not wait on one stuck request. Three strategies, compared fairly (they take
turns, so all three see the same Google server conditions):

    none   one request, wait as long as it takes            (what we had)
    retry  no first word in 1.5 s -> CANCEL it, ask again   (Pipecat built-in)
    hedge  no first word in 1.5 s -> ask AGAIN in parallel, and once more at
           3.0 s; the first one to answer wins, the rest are cancelled

    median = a typical reply   p90 = 1 in 10 is slower   >2s = caller notices

Run from the project root:
    python phase2/llm_stall_test.py                       # compare all 3, 15 rounds
    python phase2/llm_stall_test.py --strategies none --n 20 --model gemini-3.1-flash-lite
"""

import argparse
import asyncio
import os
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase1"))
from llm import build_system_prompt  # noqa: E402

load_dotenv()

HEDGE_AFTER = (1.5, 3.0)   # start an extra request at these moments if still silent
GIVE_UP = 25.0             # never wait longer than this (counts as a 25 s stall)

# Realistic caller lines (varied, so the replies aren't identical each time).
CALLER_LINES = [
    "Hello?", "My name is Shashank.", "I want to know about my order.",
    "The order number is 14283.", "Can you connect me to an agent?",
    "What are your delivery times?", "Okay, thank you.", "My product arrived broken.",
]


class Gemini:
    def __init__(self, model: str):
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = model
        self.config = types.GenerateContentConfig(      # same settings as the agent
            system_instruction=build_system_prompt("en"),
            temperature=0.4,
            max_output_tokens=300,
            thinking_config=types.ThinkingConfig(thinking_level="minimal"),
        )

    async def first_word(self, line: str) -> None:
        """Send one streamed request; return as soon as the first word arrives."""
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model, contents=line, config=self.config)
        async for chunk in stream:
            if chunk.text:
                return


async def none(g: Gemini, line: str) -> None:
    await asyncio.wait_for(g.first_word(line), GIVE_UP)


async def retry(g: Gemini, line: str) -> None:
    try:
        await asyncio.wait_for(g.first_word(line), HEDGE_AFTER[0])   # cancelled if late
    except asyncio.TimeoutError:
        await asyncio.wait_for(g.first_word(line), GIVE_UP)


async def hedge(g: Gemini, line: str) -> None:
    t0 = time.perf_counter()
    pending = {asyncio.create_task(g.first_word(line))}
    extra_at = list(HEDGE_AFTER)          # moments (s after t0) to add one more request
    try:
        while pending:
            deadline = extra_at[0] if extra_at else GIVE_UP
            done, pending = await asyncio.wait(
                pending, timeout=max(0.0, deadline - (time.perf_counter() - t0)),
                return_when=asyncio.FIRST_COMPLETED)
            if any(not t.exception() for t in done):
                return                                    # first word arrived - we win
            if not done:                                  # nobody answered yet
                if not extra_at:
                    raise asyncio.TimeoutError
                extra_at.pop(0)
                pending.add(asyncio.create_task(g.first_word(line)))  # one more, in parallel
        raise asyncio.TimeoutError                        # every request failed
    finally:
        for t in pending:
            t.cancel()                                    # losers are cancelled


async def timed(strategy, g: Gemini, line: str) -> float:
    t0 = time.perf_counter()
    try:
        await strategy(g, line)
        return time.perf_counter() - t0
    except asyncio.TimeoutError:
        return GIVE_UP


def report(name: str, xs: list[float]) -> str:
    s = sorted(xs)
    p90 = s[min(len(s) - 1, int(0.9 * len(s)))]
    stalls = sum(t > 2 for t in s)
    return (f"{name:<6} median {statistics.median(s):5.2f} s | p90 {p90:5.2f} s | "
            f"max {s[-1]:5.2f} s | stalls >2 s: {stalls}/{len(s)}")


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=15, help="rounds (each strategy once per round)")
    p.add_argument("--model", default=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    p.add_argument("--strategies", default="none,retry,hedge")
    p.add_argument("--pause", type=float, default=3.0, help="seconds between requests "
                   "(the free tier allows only a few requests per minute)")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    strategies = {name: globals()[name] for name in args.strategies.split(",")}
    g = Gemini(args.model)
    print(f"🧠 {args.model}: {args.n} rounds of {', '.join(strategies)} "
          f"(first-word time)\n")

    results: dict[str, list[float]] = {name: [] for name in strategies}
    for i in range(args.n):
        line = CALLER_LINES[i % len(CALLER_LINES)]
        cells = []
        for name, strategy in strategies.items():
            try:
                t = await timed(strategy, g, line)
            except (errors.ClientError, errors.ServerError) as e:
                cells.append(f"{name} ERROR {e.code}")
                continue
            results[name].append(t)
            flag = "❌" if t > 2 else ("⚠" if t > 1 else " ")
            cells.append(f"{name} {t:5.2f} s {flag}")
            await asyncio.sleep(args.pause)
        print(f"  {i + 1:>2}.  " + "  |  ".join(cells))

    print()
    for name, xs in results.items():
        if xs:
            print("⏱  " + report(name, xs))


if __name__ == "__main__":
    asyncio.run(main())
