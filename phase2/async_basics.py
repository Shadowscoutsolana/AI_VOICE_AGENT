"""
async_basics.py - Phase 2, Step 2.1: doing several things at once

No APIs here - just simulated timings (asyncio.sleep) so you can SEE each idea.
Run from the project root:
    python phase2/async_basics.py

Four tools:
  async def / await      "this step waits - do other work meanwhile"
  asyncio.create_task()  start something running in the background
  asyncio.Queue          a conveyor belt between tasks
  task.cancel()          stop a task immediately (-> interruptions!)
"""

import asyncio
import time

T0 = time.perf_counter()


def log(who: str, msg: str) -> None:
    print(f"  [{time.perf_counter() - T0:4.1f}s] {who:<9} {msg}")


# ---------------------------------------------------------------------------
# Lesson 1: sequential vs concurrent
# Three independent waits (like warming up STT, LLM and TTS connections).
# ---------------------------------------------------------------------------
async def warm(name: str, seconds: float) -> None:
    log(name, "connecting...")
    await asyncio.sleep(seconds)     # await = "I'm waiting; run something else meanwhile"
    log(name, "ready")


async def lesson_1() -> None:
    global T0
    print("\nLESSON 1a - one after another (what Phase 1 did):")
    T0 = time.perf_counter()
    await warm("STT", 1.0)
    await warm("LLM", 1.0)
    await warm("TTS", 1.0)
    print(f"  total: {time.perf_counter() - T0:.1f}s")

    print("\nLESSON 1b - all at once with asyncio.gather:")
    T0 = time.perf_counter()
    await asyncio.gather(warm("STT", 1.0), warm("LLM", 1.0), warm("TTS", 1.0))
    print(f"  total: {time.perf_counter() - T0:.1f}s   <- same work, a third of the time")


# ---------------------------------------------------------------------------
# Lesson 2: a background task - the mic keeps listening WHILE the agent speaks
# (Phase 1's mic was deaf during speech - this is the fix.)
# ---------------------------------------------------------------------------
async def mic_listener() -> None:
    n = 0
    while True:                       # runs forever until cancelled
        await asyncio.sleep(0.5)
        n += 1
        log("🎤 mic", f"still listening (chunk {n})")


async def agent_speaks(sentence: str) -> None:
    for word in sentence.split():
        log("🔊 agent", word)
        await asyncio.sleep(0.35)     # pretend each word takes 0.35 s to say


async def lesson_2() -> None:
    global T0
    print("\nLESSON 2 - background task: mic listens while the agent speaks")
    T0 = time.perf_counter()
    mic = asyncio.create_task(mic_listener())          # starts running in the background
    await agent_speaks("Hello! Thanks for calling. How can I help?")
    mic.cancel()                                       # stop the background task
    log("main", "mic task cancelled")


# ---------------------------------------------------------------------------
# Lesson 3: interruption = cancelling the speaking task
# ---------------------------------------------------------------------------
async def caller_interrupts_after(seconds: float, speaking: asyncio.Task) -> None:
    await asyncio.sleep(seconds)
    log("🎤 mic", "CALLER STARTED TALKING -> interrupt!")
    speaking.cancel()                  # stop the agent immediately, mid-sentence


async def lesson_3() -> None:
    global T0
    print("\nLESSON 3 - interruption (barge-in): cancel the speaking task")
    T0 = time.perf_counter()
    spoken: list[str] = []             # what the caller ACTUALLY heard

    async def speak_tracked(sentence: str) -> None:
        for word in sentence.split():
            log("🔊 agent", word)
            spoken.append(word)
            await asyncio.sleep(0.35)

    planned = "Your standard delivery usually takes a few days depending on your location."
    speaking = asyncio.create_task(speak_tracked(planned))
    asyncio.create_task(caller_interrupts_after(1.2, speaking))
    try:
        await speaking
    except asyncio.CancelledError:
        log("main", "speaking was cancelled")

    # Key idea for later: save only what was heard, not what was planned.
    print(f"\n  planned : \"{planned}\"")
    print(f"  heard   : \"{' '.join(spoken)}...\"   <- this goes into the conversation history")


# ---------------------------------------------------------------------------
# Lesson 4: a pipeline of tasks connected by queues (conveyor belts)
#   mic -> [queue] -> STT -> [queue] -> LLM -> [queue] -> TTS
# Every stage works at the same time on different pieces.
# ---------------------------------------------------------------------------
async def lesson_4() -> None:
    global T0
    print("\nLESSON 4 - pipeline: stages connected by queues, all working at once")
    T0 = time.perf_counter()
    text_q: asyncio.Queue = asyncio.Queue()
    sentence_q: asyncio.Queue = asyncio.Queue()

    async def llm_stage() -> None:
        await text_q.get()                         # wait for the caller's words
        for s in ["Oh, I'm sorry to hear that.", "Could you tell me your order number?"]:
            await asyncio.sleep(0.4)               # the LLM produces one sentence at a time
            log("🧠 llm", f"wrote: {s}")
            await sentence_q.put(s)                # hand it on IMMEDIATELY
        await sentence_q.put(None)                 # None = "no more"

    async def tts_stage() -> None:
        while (s := await sentence_q.get()) is not None:
            log("🔊 tts", f"speaking: {s}")        # starts while the LLM is still writing
            await asyncio.sleep(0.6)

    stages = [asyncio.create_task(llm_stage()), asyncio.create_task(tts_stage())]
    log("📝 stt", "caller said: 'my massager is broken'")
    await text_q.put("my massager is broken")
    await asyncio.gather(*stages)
    print("  -> the agent started speaking after 0.4s, not after the whole reply was written")


async def main() -> None:
    await lesson_1()
    await lesson_2()
    await lesson_3()
    await lesson_4()


if __name__ == "__main__":
    asyncio.run(main())   # starts the "event loop" that switches between tasks
