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

Phase 8 - BACKUP ROUTES. A hedge helps when Google is slow, not when it says NO:
"429 quota used up" (free tier: a daily request limit PER MODEL), a revoked key, a
model that was retired. So the service has a list of routes, tried in order:

    route 1  GEMINI_MODEL           with GEMINI_API_KEY        (the normal one)
    route 2+ GEMINI_FALLBACK_MODELS with GEMINI_API_KEY        (own daily quota each)
    then     the same models        with GEMINI_BACKUP_API_KEY (optional)

A route that says NO rests for a while (quota: 1 min, daily quota: 1 h, bad key /
unknown model: for good) and the request moves to the next route at once - the
caller doesn't notice. If NO route answers, Sneha says a short sorry line
(languages.py llm_down) and ends the call, instead of leaving the caller in silence.
"""

import asyncio
import copy
import os
import time
from dataclasses import dataclass
from typing import AsyncIterator

from google.genai import errors as genai_errors
from google.genai import types as genai_types
from loguru import logger
from pipecat.adapters.llm.services.gemini_adapter import GeminiLLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService

# Moments (seconds after the first request) to start one more parallel request.
HEDGE_AFTER = tuple(float(x) for x in os.getenv("LLM_HEDGE_AFTER_SECONDS", "1.5,3.0").split(","))
GIVE_UP_SECS = 20.0
# Phase 8: backup models (comma list; each has its own free daily quota) and an
# optional second key (another Google project = another quota).
FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-2.5-flash-lite").split(",") if m.strip()]
MAX_FAILED_REQUESTS = 4         # per turn, then give up (the sorry line)
END_CALL = "[END_CALL]"         # same tag the LLM uses for its goodbye (call_ender.py)


def rest_seconds(error: BaseException) -> float | None:
    """How long a route should rest after this error. None = not the route's fault
    (a network blip) - just try again."""
    if not isinstance(error, genai_errors.APIError):
        return None
    if error.code == 429:                                   # quota used up
        return 3600.0 if "PerDay" in str(error) else 60.0
    if error.code in (401, 403, 404):                       # bad key / no such model
        return float("inf")
    if error.code >= 500:                                   # Google's side is failing
        return 15.0
    return 0.0          # other 4xx: this request was refused - try the next route


@dataclass
class Route:
    service: GoogleLLMService       # whose _stream_content() sends the request
    label: str                      # for logs: model (+ "backup key")
    resting_until: float = 0.0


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


class _BackupRoute(GoogleLLMService):
    """A second Gemini client with another model and/or key. Never put in a pipeline:
    only its _stream_content() is used, so it builds requests exactly like the main one."""
    adapter_class = ToolResultWithoutIdAdapter


class HedgedGoogleLLMService(GoogleLLMService):
    adapter_class = ToolResultWithoutIdAdapter      # Phase 4: see the class above

    def __init__(self, *args, hedge_after: tuple[float, ...] = HEDGE_AFTER,
                 give_up_secs: float = GIVE_UP_SECS, fallback_models: list[str] | None = None,
                 backup_api_key: str | None = None, failure_text: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._hedge_after = hedge_after
        self._give_up = give_up_secs
        self._failure_text = failure_text           # Phase 8: sorry line (llm_down)
        self.last_attempts = 0      # how many requests the last turn needed (for tests/logs)
        self.gave_up = False        # Phase 8: True once the sorry line was used
        self.routes = self._build_routes(
            FALLBACK_MODELS if fallback_models is None else fallback_models,
            os.getenv("GEMINI_BACKUP_API_KEY", "") if backup_api_key is None else backup_api_key)
        self._route_in_use = 0

    def _build_routes(self, fallback_models, backup_key) -> list[Route]:
        model = self._settings.model
        routes = [Route(self, model)]
        keys = [(self._api_key, "")] + ([(backup_key, " (backup key)")] if backup_key else [])
        for key, tag in keys:
            for m in [model, *fallback_models]:
                if (key, m) == (self._api_key, model) or any(
                        r.label == m + tag for r in routes):
                    continue
                settings = copy.deepcopy(self._settings)
                settings.extensions = []        # the backup attaches its own
                settings.model = m
                routes.append(Route(_BackupRoute(api_key=key, settings=settings), m + tag))
        return routes

    def _pick_route(self, skip: set[int]) -> int | None:
        """The first route that hasn't failed this turn and isn't resting."""
        now = time.monotonic()
        for i, route in enumerate(self.routes):
            if i not in skip and route.resting_until <= now:
                return i
        return None

    def _route_failed(self, i: int, error: BaseException, skip: set[int]) -> None:
        rest = rest_seconds(error)
        if rest is None:
            return                                  # network blip: same route may retry
        skip.add(i)
        if rest > 0:
            self.routes[i].resting_until = time.monotonic() + rest
            why = getattr(error, "code", "?")
            logger.warning(f"{self}: route '{self.routes[i].label}' refused ({why}) - "
                           f"resting {'for good' if rest == float('inf') else f'{rest:.0f} s'}")

    async def _attempt(self, context: LLMContext, route: int):
        """One request. Returns (its stream, its first chunk) once the first chunk arrives."""
        stream = (await self.routes[route].service._stream_content(context)).__aiter__()
        try:
            first = await stream.__anext__()    # the request is really sent here
        except BaseException:
            await _close(stream)
            raise
        return stream, first

    async def _race(self, context: LLMContext):
        """Start requests on the hedge schedule; return the first one that answers.
        A request that is REFUSED moves on to the next route at once (Phase 8)."""
        t0 = time.perf_counter()
        schedule = list(self._hedge_after)
        tasks: dict[asyncio.Task, int] = {}         # request -> its route
        skip: set[int] = set()                      # routes that failed this turn
        last_error: BaseException | None = None
        failures = 0

        def start_one() -> bool:
            route = self._pick_route(skip)
            if route is None:
                return False
            tasks[asyncio.create_task(self._attempt(context, route))] = route
            return True

        if not start_one():
            raise RuntimeError("every LLM route is resting (quota / key problems)")
        try:
            while True:
                running = [t for t in tasks if not t.done()]
                deadline = schedule[0] if schedule else self._give_up
                timeout = max(0.0, deadline - (time.perf_counter() - t0))
                if running:
                    await asyncio.wait(running, timeout=timeout,
                                       return_when=asyncio.FIRST_COMPLETED)
                for t in [t for t in tasks if t.done()]:
                    route = tasks.pop(t)
                    if t.cancelled():
                        continue
                    if t.exception() is None:
                        self.last_attempts = failures + len(tasks) + 1
                        if self.last_attempts > 1:
                            logger.info(f"{self}: answered by request {self.last_attempts} "
                                        f"(route '{self.routes[route].label}')")
                        if route != self._route_in_use:
                            logger.warning(f"{self}: now answering with "
                                           f"'{self.routes[route].label}'")
                            self._route_in_use = route
                        return t.result()
                    last_error = t.exception()
                    failures += 1
                    self._route_failed(route, last_error, skip)
                elapsed = time.perf_counter() - t0
                if not tasks:                       # nothing in flight: all failed so far
                    if failures >= MAX_FAILED_REQUESTS or elapsed >= self._give_up \
                            or not start_one():
                        raise last_error or TimeoutError("no LLM route answered")
                elif schedule and elapsed >= schedule[0]:
                    schedule.pop(0)
                    start_one()                     # still silent -> one more, in parallel
                elif not schedule and elapsed >= self._give_up:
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

    def _sorry_chunk(self):
        """A made-up Gemini answer holding the sorry line + the hang-up tag, so it flows
        through the normal path: spoken by TTS, then call_ender.py ends the call."""
        return genai_types.GenerateContentResponse(candidates=[genai_types.Candidate(
            content=genai_types.Content(role="model", parts=[
                genai_types.Part(text=f"{self._failure_text} {END_CALL}")]),
            finish_reason=genai_types.FinishReason.STOP)])

    async def _stream_response(self, context: LLMContext) -> AsyncIterator:
        try:
            stream, first = await self._race(context)
        except asyncio.CancelledError:
            raise
        except BaseException as e:
            if not self._failure_text:
                raise                               # old behaviour: Pipecat logs the error
            self.gave_up = True
            logger.error(f"{self}: no LLM answered ({type(e).__name__}: {str(e)[:120]}) "
                         f"- saying sorry and ending the call")
            print("⚠  the language model is not answering (quota / outage) - "
                  "Sneha apologises and ends the call", flush=True)
            yield self._sorry_chunk()
            return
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

    async def _close_backups(self):
        for route in self.routes[1:]:
            await route.service._close_client()

    async def stop(self, frame):
        await super().stop(frame)
        await self._close_backups()

    async def cancel(self, frame):
        await super().cancel(frame)
        await self._close_backups()

    async def cleanup(self):
        await super().cleanup()
        await self._close_backups()


async def _close(stream) -> None:
    aclose = getattr(stream, "aclose", None)
    if aclose:
        try:
            await aclose()
        except BaseException:
            pass
