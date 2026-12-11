"""retriever.py - Phase 3, step 3.4: give Gemini the right facts on every caller turn.

Where it sits in the pipeline:

    mic -> STT -> user aggregator -> [KnowledgeRetriever] -> Gemini -> TTS -> speaker

When the caller finishes a turn, the user aggregator sends Gemini the conversation
(an LLMContextFrame). We catch that frame, search the knowledge base with what the
caller just said, and hand Gemini a COPY of the conversation in which the latest
caller message also carries the 4 best sections:

    [STORE INFO - from Saffron Lane's documents, found for the caller's last message]
    Returns, exchanges and refunds > Refund timelines
    The refund starts after ...
    ...
    [END STORE INFO]
    Caller said: How long will my refund take?

Why a copy? The real conversation memory stays clean - only what was actually SAID
is kept. Old store info isn't piled up turn after turn; each turn gets fresh info.
Gemini's answer is still saved to the real memory (by the assistant aggregator).

Which sections? ONE search per turn (find_sections):
  - the caller's LATEST message alone -> its 3 best sections. Needed for topic switches:
    in a live call "Do you sell laptops?" searched together with the previous "Can I
    return earrings?" found only return policies.
  - + the best section from the PREVIOUS turn. Needed for follow-ups like "And to
    Guwahati?", which mean little on their own - the previous turn's "Delivery times"
    is exactly what they need. (A second search would do the same but costs another
    100-300 ms of CPU per turn - measured.)

Loading the knowledge base takes ~6 s (e5 model 4.5 s + Chroma). It starts in the
background when the call starts, while Sneha says the greeting (~5 s); the first
search waits for it only if it isn't ready yet.
"""

import asyncio
import copy
import time
from typing import Callable

from loguru import logger

from pipecat.frames.frames import Frame, LLMContextFrame, StartFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from knowledge_base import TOP_K, Hit, KnowledgeBase


def _text_of(msg: dict) -> str:
    content = msg.get("content", "")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def search_query(messages: list[dict], n: int = 2) -> str:
    """The caller's last n messages, oldest first - what we search with."""
    said = [_text_of(m) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    return " ".join(s for s in said[-n:] if s.strip())


def find_sections(kb: KnowledgeBase, messages: list[dict], k: int = TOP_K,
                  previous: list[Hit] | None = None) -> list[Hit]:
    """k sections: the best k-1 for the latest message + the previous turn's best one."""
    latest = search_query(messages, 1)
    if not latest:
        return []
    hits = kb.search(latest, k)
    carried = [h for h in (previous or [])[:1] if h.id not in {x.id for x in hits[:k - 1]}]
    return (hits[:k - 1] + carried + hits[k - 1:])[:k]


def format_knowledge(business_name: str, hits: list[Hit]) -> str:
    sections = "\n\n".join(h.text for h in hits)
    return (f"[STORE INFO - excerpts from {business_name}'s documents, found by searching "
            f"for the caller's last message. Not said by the caller. Some may be unrelated.]\n"
            f"{sections}\n[END STORE INFO]")


def with_knowledge(context: LLMContext, knowledge: str) -> LLMContext:
    """A copy of the conversation whose LAST caller message carries the store info."""
    messages = copy.deepcopy(context.messages)
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            msg["content"] = f"{knowledge}\n\nCaller said: {_text_of(msg)}"
            break
    return LLMContext(messages=messages, tools=context.tools, tool_choice=context.tool_choice)


class KnowledgeRetriever(FrameProcessor):
    def __init__(self, load_kb: Callable[[], KnowledgeBase], business_name: str,
                 k: int = TOP_K, verbose: bool = True):
        super().__init__()
        self._load_kb = load_kb
        self._business_name = business_name
        self._k = k
        self._verbose = verbose
        self._kb_task: asyncio.Task | None = None
        self.last_hits: list[Hit] = []          # this turn's sections (next turn reuses the best)
        self.last_knowledge = ""                # this turn's [STORE INFO] text - Phase 4 reuses
                                                # it when Gemini runs again after a tool call

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame) and self._kb_task is None:
            # Start loading NOW, in a worker thread, so the greeting isn't delayed.
            self._kb_task = asyncio.create_task(asyncio.to_thread(self._load_kb))

        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            frame = await self._add_knowledge(frame)

        await self.push_frame(frame, direction)

    async def _kb(self) -> KnowledgeBase:
        if self._kb_task is None:
            self._kb_task = asyncio.create_task(asyncio.to_thread(self._load_kb))
        if not self._kb_task.done() and self._verbose:
            print("📚  knowledge base still loading - waiting for it...", flush=True)
        return await self._kb_task

    async def _add_knowledge(self, frame: LLMContextFrame) -> LLMContextFrame:
        if not search_query(frame.context.messages):
            return frame                         # nothing said yet - nothing to look up
        try:
            kb = await self._kb()
            t = time.perf_counter()
            # The search is CPU work (~80 ms): run it in a thread so audio keeps flowing.
            hits = await asyncio.to_thread(
                find_sections, kb, frame.context.messages, self._k, self.last_hits)
            ms = (time.perf_counter() - t) * 1000
        except Exception as e:                   # never let a search problem kill the call
            logger.error(f"knowledge search failed: {e}")
            return frame
        self.last_hits = hits
        if self._verbose:
            print(f"📚  {len(hits)} sections in {ms:.0f} ms: "
                  f"{' | '.join(h.heading for h in hits)}", flush=True)
        knowledge = format_knowledge(self._business_name, hits)
        self.last_knowledge = knowledge
        return LLMContextFrame(context=with_knowledge(frame.context, knowledge),
                               speculation=frame.speculation)
