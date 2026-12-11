"""
hedged_llm.py - Phase 2: Gemini without the long silences ("hedged requests")

The problem (measured with phase2/llm_stall_test.py): on the free tier ~30% of
requests get stuck in Google's queue for 2-14 s, at random. A request that isn't
stuck answers in < 1 s.

Pipecat's built-in fix (retry_on_timeout) waits, CANCELS the stuck request and
asks ONCE more. In a live call the second one got stuck too (7.3 s, 6.0 s).

A hedge never throws a request away while it might still answer - it RACES them:

    0.0 s  request 1 ───────────(stuck)──────────── ✗ cancelled
    1.5 s  still silent -> request 2 ──"Sure, ..."→ ✅ first word wins
    3.0 s  still silent -> request 3   (only if needed)
    20 s   nothing at all -> give up   (same limit Pipecat uses)

The winner's words stream on to Cartesia as usual; the losers are cancelled at
once. Extra requests are only sent when one is stuck, so a normal turn still
costs exactly one request.

How: Pipecat's GoogleLLMService gets its words from one method,
_stream_response(). We subclass the service and replace just that method.
It's an internal method, so this is tied to the Pipecat version pinned in
requirements.txt (1.18.0) - re-check it when upgrading Pipecat.
"""

import asyncio
import os
import time
from typing import AsyncIterator

from loguru import logger
from pipecat.adapters.llm.services.gemini_adapter import GeminiLLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService

# Moments (seconds after the first request) to start one more parallel request.
HEDGE_AFTER = tuple(float(x) for x in os.getenv("LLM_HEDGE_AFTER_SECONDS", "1.5,3.0").split(","))
GIVE_UP_SECS = 20.0


class ToolResultWithoutIdAdapter(GeminiLLMAdapter):
    """Phase 4 fix: send tool RESULTS to Gemini without the call id.

    Pipecat copies the function call's id onto the function response. With that id,
    Gemini 3.5 flash-lite's answer after a tool call often starts with leaked internal
    text that would be SPOKEN: "_thought", "_roto_thought", "id:call_xSSc...",
    "_at_once_with_proper_spacing...". Measured on the SAME captured request
    (2026-12-11): with the id 5/8 and 2/8 clean; without it 5/5 clean, and 8/8 clean
    through our own text loop (phase4/tool_chat.py), which never sent it (13/13).
    The id on the CALL itself stays - Gemini's thought signature belongs to it.
    """

    def _from_standard_message(self, message, *, params):
        result = super()._from_standard_message(message, params=params)
        for part in (result.content.parts or []) if result.content else []:
            if part.function_response is not None:
                part.function_response.id = None
        return result


class HedgedGoogleLLMService(GoogleLLMService):
    adapter_class = ToolResultWithoutIdAdapter      # Phase 4: see the class above
    def __init__(self, *args, hedge_after: tuple[float, ...] = HEDGE_AFTER,
                 give_up_secs: float = GIVE_UP_SECS, **kwargs):
        super().__init__(*args, **kwargs)
        self._hedge_after = hedge_after
        self._give_up = give_up_secs
        self.last_attempts = 0      # how many requests the last turn needed (for tests/logs)

    async def _attempt(self, context: LLMContext):
        """One request. Returns (its stream, its first chunk) once the first chunk arrives."""
        stream = (await self._stream_content(context)).__aiter__()
        try:
            first = await stream.__anext__()    # the request is really sent here
        except BaseException:
            await _close(stream)
            raise
        return stream, first

    async def _race(self, context: LLMContext):
        """Start requests on the hedge schedule; return the first one that answers."""
        t0 = time.perf_counter()
        schedule = list(self._hedge_after)
        tasks: list[asyncio.Task] = []
        last_error: BaseException | None = None

        def start_one():
            tasks.append(asyncio.create_task(self._attempt(context)))

        start_one()
        try:
            while True:
                running = [t for t in tasks if not t.done()]
                deadline = schedule[0] if schedule else self._give_up
                timeout = max(0.0, deadline - (time.perf_counter() - t0))
                if running:
                    await asyncio.wait(running, timeout=timeout,
                                       return_when=asyncio.FIRST_COMPLETED)
                for t in tasks:
                    if t.done() and not t.cancelled():
                        if t.exception() is None:
                            self.last_attempts = len(tasks)
                            if len(tasks) > 1:
                                logger.info(f"{self}: hedge won by request "
                                            f"{tasks.index(t) + 1} of {len(tasks)}")
                            winner = t
                            tasks.remove(t)
                            return winner.result()
                        last_error = t.exception()
                tasks[:] = [t for t in tasks if not t.done()]
                elapsed = time.perf_counter() - t0
                if schedule and (elapsed >= schedule[0] or not tasks):
                    schedule.pop(0)
                    start_one()                     # still silent -> one more, in parallel
                elif not schedule and (elapsed >= self._give_up or not tasks):
                    if last_error is not None and not tasks:
                        raise last_error            # every request failed with an error
                    raise TimeoutError(f"no reply from Gemini in {self._give_up:.0f} s")
        finally:
            for t in tasks:                         # cancel the losers
                t.cancel()
            for t in tasks:
                try:
                    stream, _ = await t             # a loser that finished anyway -> close it
                    await _close(stream)
                except BaseException:
                    pass

    async def _stream_response(self, context: LLMContext) -> AsyncIterator:
        stream, first = await self._race(context)
        try:
            yield first
            while True:                             # after the first word: same idle
                try:                                # limit as Pipecat (no 20 s gaps)
                    chunk = await asyncio.wait_for(stream.__anext__(),
                                                   self._stream_idle_timeout_secs)
                except StopAsyncIteration:
                    return
                yield chunk
        finally:
            await _close(stream)


async def _close(stream) -> None:
    aclose = getattr(stream, "aclose", None)
    if aclose:
        try:
            await aclose()
        except BaseException:
            pass
