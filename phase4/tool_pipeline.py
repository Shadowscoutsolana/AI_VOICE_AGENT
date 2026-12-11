"""tool_pipeline.py - Phase 4, step 4.3: Sneha's tools inside the live Pipecat call.

How Pipecat runs a tool (read from Pipecat 1.18's source, not assumed):

    caller's turn -> user aggregator -> 📚 retriever -> 🧠 LLM (round 1)
        Gemini answers with a function call instead of words
    🧠 LLM runs our handler (register_order_tools) -> result_callback(result)
        -> FunctionCallResultFrame travels DOWN to the assistant aggregator,
           which adds the call + result to the conversation and sends the context
           back UP the pipeline:   assistant agg -> ... -> tts -> 📴 -> 🧠 LLM (round 2)
        Gemini now answers in words, using the result.

Two problems with that, and the two pieces below that fix them:

1. Round 2 comes from BELOW the LLM, so it never passes the 📚 retriever: Gemini
   would answer "it's shipped, so..." WITHOUT the store's documents (what to do
   instead, refund days...). KnowledgeForToolRounds sits right below the LLM and
   attaches the SAME [STORE INFO] the retriever found for this turn.

2. Two Gemini rounds = ~2 s of silence (measured in step 4.2), and Gemini never
   says "let me check" by itself (0 of 22 tool turns). ToolFiller plays a short
   cached phrase ("One moment, let me check.") - free, no TTS round trip.
   WHEN matters: the result frame is a DataFrame, so it queues in order behind
   audio. Filler pushed BEFORE the result -> the result waits until the filler has
   finished playing, and only then round 2 starts (filler + round 2, one after the
   other). Pushed right AFTER the result -> round 2 runs WHILE the filler plays.
"""

import asyncio
import time

from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import Frame, LLMContextFrame, OutputAudioRawFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams

from orders import OrderStore
from retriever import with_knowledge
from tools import TOOLS, run_tool, short_result

LOOKUP_TOOLS = {"check_order_status"}          # everything else is an "action" (cancel, ticket)


def tools_schema() -> ToolsSchema:
    """Our neutral tool specs (tools.py) -> Pipecat's format. Pipecat's Google adapter
    turns these into Gemini function declarations."""
    return ToolsSchema(standard_tools=[
        FunctionSchema(name=t.name, description=t.description,
                       properties=t.parameters["properties"],
                       required=list(t.parameters.get("required", [])))
        for t in TOOLS])


class ToolFiller:
    """Plays "One moment, let me check." while Gemini's second round runs - at most once
    per caller turn (two tools in one turn shouldn't mean two fillers). The audio is NOT
    added to the conversation memory: it's a sound, not part of the dialogue."""

    def __init__(self, context: LLMContext, lang, make_audio=None, sample_rate: int | None = None):
        if make_audio is None:                       # real call: cached Sarvam audio (voice.py)
            from voice import SAMPLE_RATE, phrase_audio
            make_audio, sample_rate = phrase_audio, SAMPLE_RATE
        self._context = context
        self._rate = sample_rate
        self._phrases = {"lookup": lang.filler_lookup, "action": lang.filler_action}
        # Made now (before the call), so the call itself never waits for synthesis.
        self._pcm = {kind: make_audio(text, lang, f"filler_{kind}")[0]
                     for kind, text in self._phrases.items()}
        self._played_for_turn = -1
        self.played: list[str] = []                  # for tests / logs

    def _caller_turns(self) -> int:
        return sum(1 for m in self._context.messages
                   if isinstance(m, dict) and m.get("role") == "user")

    async def maybe_play(self, llm, function_name: str) -> None:
        turn = self._caller_turns()
        if turn == self._played_for_turn:
            return
        self._played_for_turn = turn
        kind = "lookup" if function_name in LOOKUP_TOOLS else "action"
        self.played.append(self._phrases[kind])
        print(f"⏳  filler: \"{self._phrases[kind]}\"", flush=True)
        await llm.push_frame(OutputAudioRawFrame(audio=self._pcm[kind], sample_rate=self._rate,
                                                 num_channels=1))


def register_order_tools(llm, store: OrderStore, filler: ToolFiller | None = None,
                         call_state: dict | None = None) -> dict:
    """Tell the LLM service which Python function answers each tool. Returns the call's
    state dict (Phase 6: wrong-digit counter; the phone server adds the caller ID)."""
    call_state = {} if call_state is None else call_state

    async def handler(params: FunctionCallParams) -> None:
        name, args = params.function_name, dict(params.arguments or {})
        t = time.perf_counter()
        # SQLite is blocking I/O -> a worker thread, so audio keeps flowing.
        result = await asyncio.to_thread(run_tool, store, name, args,
                                       list(params.context.messages), call_state)
        ms = (time.perf_counter() - t) * 1000
        shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
        print(f"🔧  {name}({shown}) -> {short_result(result)}  [{ms:.1f} ms]", flush=True)
        await params.result_callback(result)          # result first (see the module docstring)
        if filler is not None:
            try:
                await filler.maybe_play(params.llm, name)
            except Exception as e:                    # a filler problem must never break a call
                logger.error(f"filler failed: {e}")

    for tool in TOOLS:
        llm.register_function(tool.name, handler)
    return call_state


class KnowledgeForToolRounds(FrameProcessor):
    """Sits right BELOW the LLM. A context frame travelling UP is Gemini being asked again
    after a tool result - give it the same [STORE INFO] as this turn's first round."""

    def __init__(self, retriever):
        super().__init__()
        self._retriever = retriever

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if (isinstance(frame, LLMContextFrame) and direction == FrameDirection.UPSTREAM
                and self._retriever.last_knowledge):
            frame = LLMContextFrame(
                context=with_knowledge(frame.context, self._retriever.last_knowledge),
                speculation=frame.speculation)
        await self.push_frame(frame, direction)
