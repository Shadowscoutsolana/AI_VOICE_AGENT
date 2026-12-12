"""
streaming_agent.py - Phase 2, Step 2.2: the smallest real-time pipeline (Pipecat)

Same agent as Phase 1 (same prompt, same Sneha voice), new plumbing:

  Phase 1:  record ALL -> upload -> STT -> LLM (whole reply) -> TTS (whole reply) -> play
  Phase 2:  everything streams, as small FRAMES flowing through PROCESSORS at once

    transport.input()      🎤 mic, ALWAYS listening (emits audio frames every few ms)
    stt                    📝 Deepgram over a WebSocket - transcribes while you speak
    user aggregator        👂 Silero VAD (an ML model): decides when your turn ended,
                              then adds your words to the conversation context
    llm                    🧠 Gemini, streaming tokens as they're generated
    tts                    🔊 Cartesia over a WebSocket - speaks sentence by sentence
    transport.output()     🔈 speaker, plays small chunks (can stop mid-word)
    assistant aggregator   📝 adds what the agent said to the context

Interruptions come built in: if the VAD hears you while Sneha speaks, Pipecat
cancels the LLM/TTS work in flight and stops playback (the 2.1 Lesson 3 idea).

Run from the project root (USE HEADPHONES - otherwise the mic hears Sneha and
she will "interrupt herself"):
    python phase2/streaming_agent.py
    python phase2/streaming_agent.py --language hi
"""

import argparse
from dataclasses import dataclass, field
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

# Reuse Phase 1's prompt + language settings - same agent, new plumbing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase1"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase3"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase4"))
from languages import get_language  # noqa: E402
from llm import build_system_prompt  # noqa: E402
from business import Business, BusinessError, load_business  # noqa: E402  (Phase 3)
from knowledge_base import KnowledgeBase  # noqa: E402
from retriever import KnowledgeRetriever  # noqa: E402
from orders import OrderStore, open_order_store  # noqa: E402  (Phase 4)
from tool_pipeline import (  # noqa: E402
    KnowledgeForToolRounds, ToolFiller, register_order_tools, tools_schema)
from call_recorder import create_recorder  # noqa: E402  (same folder as this file)
from call_ender import CallEnder  # noqa: E402
from name_guard import NameGuard  # noqa: E402
from quick_stt import QuickStartDeepgramSTTService  # noqa: E402
from voice import PROVIDER, SAMPLE_RATE, CreditMeter, create_tts, greeting_audio  # noqa: E402
from hedged_llm import HedgedGoogleLLMService  # noqa: E402
from interruptions import WordsInterruptStrategy  # noqa: E402
from silence import SILENCE_TIMEOUT, SilenceHandler  # noqa: E402
from turn_end import TurnEndStrategy  # noqa: E402
from turn_monitor import TurnMonitor  # noqa: E402

from pipecat.audio.vad.silero import SileroVADAnalyzer  # noqa: E402
from pipecat.audio.vad.vad_analyzer import VADParams  # noqa: E402
from pipecat.frames.frames import OutputAudioRawFrame  # noqa: E402
from pipecat.turns.user_turn_strategies import UserTurnStrategies  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import WorkerRunner  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.processors.frame_processor import FrameProcessor  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.aggregators.llm_response_universal import (  # noqa: E402
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.deepgram.stt import DeepgramSTTService, DeepgramSTTSettings  # noqa: E402
from pipecat.services.google.llm import GoogleLLMSettings  # noqa: E402
from pipecat.transports.local.audio import (  # noqa: E402
    LocalAudioTransport,
    LocalAudioTransportParams,
)

load_dotenv()


def build_pipeline(language: str, audio_in: FrameProcessor, audio_out: FrameProcessor,
                   **options) -> Pipeline:
    """The whole call: audio in -> the agent -> audio out. options: see build_agent."""
    agent = build_agent(language, **options)
    return Pipeline([audio_in, *agent.before_audio_out, audio_out, *agent.after_audio_out])


@dataclass
class Agent:
    """Everything of a call EXCEPT the two audio ends, in pipeline order. Phase 5: the
    phone server builds this BEFORE a call arrives (it takes ~1 s), then plugs in the
    browser's or phone line's input/output."""
    before_audio_out: list
    after_audio_out: list
    # Phase 6: per-call facts the tools may use - the phone server puts the caller ID in
    # "caller_number" so "call me back on this number" works on phone calls.
    call_state: dict = field(default_factory=dict)
    # Phase 7: the conversation (transcript + tool calls for the call log) and the
    # recording's file name in recordings/
    context: object = None
    recording: str | None = None


def build_agent(
    language: str, record: bool = True,
    meter: CreditMeter | None = None, greeting: str | None = None, silence: bool = True,
    business: Business | None = None, knowledge: bool = True,
    orders: OrderStore | None = None, knowledge_base: KnowledgeBase | None = None,
) -> Agent:
    """
    The agent's processors, with the audio input/output PLUGGED IN from outside:
    the real mic/speaker, a test's fake mic, or (Phase 5) a phone line - same agent.
    record=True saves the call to recordings/call_<time>.wav + .txt for review.
    meter counts the characters sent to the (paid) voice service.
    greeting = what Sneha already said at the start (played from a file), so the
    conversation memory begins with it and Gemini knows she asked for the name.
    business = which business this call is for (Phase 3: businesses/<id>/).
    knowledge=True: answer from the business's documents (Phase 3 RAG, retriever.py).
    orders = the business's order database -> Sneha gets tools: look up / cancel an
    order, open a ticket (Phase 4, phase4/tool_pipeline.py). None = talk only.
    knowledge_base = an already-loaded knowledge base (see load_knowledge_base). None =
    load it in the background when the call starts (fine for tests, NOT for real calls).
    """
    if orders is not None and not knowledge:
        raise ValueError("tools need the knowledge base (the tool rules refer to STORE INFO)")
    lang = get_language(language)
    business = business or load_business()
    meter = meter or CreditMeter()

    # 📝 Streaming STT: audio goes up a WebSocket continuously while you talk.
    # Phase 5: it connects in the background, so the greeting doesn't wait (quick_stt.py)
    stt = QuickStartDeepgramSTTService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        settings=DeepgramSTTSettings(
            model=os.getenv("STT_MODEL", "nova-3"),
            language=lang.stt_language,
            smart_format=True,
        ),
    )

    # 🧠 Streaming LLM: tokens are passed on as soon as Gemini produces them.
    #
    # Stall guard: on the free tier ~30% of requests get stuck in Google's queue
    # for 2-14 s, at random (phase2/llm_stall_test.py). The hedged service races
    # extra requests (at 1.5 s and 3 s) when one is stuck - see hedged_llm.py.
    llm = HedgedGoogleLLMService(
        api_key=os.environ["GEMINI_API_KEY"],
        settings=GoogleLLMSettings(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            system_instruction=build_system_prompt(
                lang.code, agent_name=business.agent_name,
                business_name=business.name, business_description=business.description,
                knowledge=knowledge, tools=orders is not None),
            temperature=0.4,
            max_tokens=300,
        ),
        failure_text=lang.llm_down,     # Phase 8: no model answers -> sorry + hang up
    )

    # 🔊 Streaming TTS: speaks as soon as a sentence is complete. Which company's
    # voice (Sarvam / Cartesia) is TTS_PROVIDER in .env - see voice.py. It also
    # strips [END_CALL] and counts the characters we're billed for.
    # 4.4: the caller's name is said only in the thank-you and the goodbye (name_guard.py)
    name_guard = NameGuard(lang.closing_phrases)
    tts = create_tts(lang, meter, business.pronunciations_for(lang.code),
                     extra_transforms=[name_guard.transform])

    # 👂 The conversation memory + turn detection, in two layers:
    #   1. Silero VAD (ML): "is this human speech?" - notices a short pause (stop_secs).
    #   2. Smart-turn (ML, Pipecat's default): "did they FINISH their thought?"
    #      "Hello... I want to check" is a pause, not the end - the Phase 1 problem.
    # Pipecat recommends stop_secs=0.2 because the smart-turn model makes the final call.
    # (Phase 1's loudness VAD needed a blunt 1.2 s wait instead.)
    #
    # Safety net: if smart-turn thinks you're NOT finished, Pipecat waits up to
    # user_turn_stop_timeout before replying anyway. The default (5 s) caused 5+ s
    # waits in testing when smart-turn misjudged a finished sentence - far too long.
    # Phase 4: the tool list lives in the context - Gemini sees it on every request.
    context = LLMContext(
        messages=[{"role": "assistant", "content": greeting}] if greeting else None,
        **({"tools": tools_schema()} if orders is not None else {}))
    name_guard.context = context
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(
                stop_secs=float(os.getenv("VAD_STOP_SECS", "0.2")),
            )),
            user_turn_stop_timeout=float(os.getenv("USER_TURN_STOP_TIMEOUT", "1.5")),
            # Step 2.5: who may cut Sneha off. Only real WORDS ("wait", "that's
            # wrong") - not coughs, noise, "mm-hmm" or "haan" (interruptions.py).
            # Step 2.6: end-of-turn = Pipecat's smart-turn + our two timing rules:
            # wait longer during numbers, end sooner after "Shashank." (turn_end.py).
            user_turn_strategies=UserTurnStrategies(
                start=[WordsInterruptStrategy(lang.backchannel_words, lang.interrupt_words)],
                stop=[TurnEndStrategy(
                    context, lang.number_request_words, lang.number_words,
                    lang.order_words)],
            ),
            # Step 2.6: Pipecat's idle detector - fires after this many seconds of
            # quiet once Sneha stops speaking (0 = off). What she SAYS: silence.py.
            user_idle_timeout=SILENCE_TIMEOUT if silence else 0,
        ),
    )
    if silence:
        SilenceHandler(context, lang).attach(aggregators.user())   # 🤫 "are you still there?"

    # 📚 Phase 3: before Gemini answers, search the business's documents and hand it
    # the 4 best sections. The knowledge base loads in the background (~6 s) while
    # Sneha says the greeting - see retriever.py.
    def open_knowledge_base() -> KnowledgeBase:
        if knowledge_base is not None:
            return knowledge_base
        kb = KnowledgeBase(business)
        print(f"   📚 knowledge base ready: {kb.sync()} ({kb.count()} sections)", flush=True)
        return kb
    retriever = [KnowledgeRetriever(open_knowledge_base, business.name)] if knowledge else []

    # 🔧 Phase 4: the tools. Gemini asks for a call -> we run it on the order DB ->
    # Gemini answers from the result (a 2nd round). Meanwhile a cached filler phrase
    # plays, and the 2nd round gets this turn's STORE INFO again (tool_pipeline.py).
    tool_round = []
    call_state: dict = {}
    if orders is not None:
        register_order_tools(llm, orders, ToolFiller(context, lang), call_state)
        tool_round = [KnowledgeForToolRounds(retriever[0])]

    # 💾 The recorder must sit AFTER audio_out: only there does it see both the
    # caller's audio (flowing down from the mic) and the agent's (played audio).
    recorder = [create_recorder(context)] if record else []

    return Agent(before_audio_out=[
        # 🎤 audio_in goes here
        stt,                     # 📝
        aggregators.user(),      # 👂 + context
        *retriever,              # 📚 look up the store's documents (Phase 3)
        llm,                     # 🧠
        *tool_round,             # 🔧 STORE INFO again for the round after a tool call
        CallEnder(context, lang.closing_phrases),  # 📴 hang up after the goodbye
        tts,                     # 🔊
        # 🔈 audio_out goes here
    ], after_audio_out=[
        *recorder,               # 💾 call_<time>.wav (L = caller, R = agent) + .txt
        aggregators.assistant(), # 📝 what the agent actually said -> context
    ], call_state=call_state, context=context,
        recording=recorder[0].wav_name if recorder else None)


def load_knowledge_base(business: Business) -> KnowledgeBase:
    """Load the documents' search index BEFORE the call (fix found in the 4.3 live call).

    Loading the 2 GB embedding model freezes Python for up to ~0.7 s at a time (measured:
    735 ms + 474 ms stalls - .tmp/load_stall.py). Done during the greeting, the speaker
    ran dry and the caller heard "can I know your ..... name". A phone server (Phase 5)
    loads it ONCE at startup and shares it with every call. The warm-up search also makes
    the caller's first question fast (it took 663 ms cold in that call, ~55 ms warm).
    """
    import time
    t = time.perf_counter()
    kb = KnowledgeBase(business)
    report = kb.sync()
    kb.search("where is my order", 1)                 # warm-up: first search is slow
    print(f"   📚 knowledge base ready in {time.perf_counter() - t:.1f} s: {report} "
          f"({kb.count()} sections)", flush=True)
    return kb


async def main(language: str, business_id: str | None = None, tools: bool = True) -> None:
    lang = get_language(language)
    # 🏢 Phase 3: who is Sneha working for on this call? (businesses/<id>/profile.yaml)
    business = load_business(business_id)
    if lang.code not in business.languages:
        raise BusinessError(f"{business.name} doesn't take calls in {lang.name} "
                            f"(profile languages: {', '.join(business.languages)})")
    print(f"\n📞 {business.name} - streaming agent (Pipecat) - {lang.name}. "
          f"{business.agent_name} will greet you. Ctrl+C to hang up.")
    print("   🎧 Use headphones, or Sneha will hear herself and interrupt herself.\n")

    # 🔧 Phase 4: the business's order database (rebuild: python phase4/seed_orders.py)
    orders = open_order_store(business) if tools else None
    if orders:
        print(f"   🔧 tools on: order lookup / cancel / ticket ({orders.db_path.name})")
    print("   📚 loading the knowledge base before the call...", flush=True)
    kb = load_knowledge_base(business)

    # 🎤🔈 Mic + speaker on this computer. (Phase 5 swaps this for a phone line.)
    transport = LocalAudioTransport(LocalAudioTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ))
    # 👋 Sneha speaks FIRST - a caller who just connected waits to hear someone.
    # The greeting never changes, so it's synthesized ONCE and saved (voice.py);
    # every later call plays the file = no voice credits spent on it.
    greeting = lang.greeting.format(agent_name=business.agent_name, business_name=business.name)
    greeting_pcm, made_now = greeting_audio(greeting, lang)
    if made_now:
        print(f"   (greeting recorded once with {PROVIDER}: {len(greeting)} chars - free from now on)")

    meter = CreditMeter()
    pipeline = build_pipeline(language, transport.input(), transport.output(),
                              meter=meter, greeting=greeting, business=business, orders=orders,
                              knowledge_base=kb)

    # 👀 Step 2.3: the turn monitor prints how each of your turns was detected, live.
    monitor = TurnMonitor()

    # enable_metrics -> Pipecat logs each service's TTFB (time to first byte)
    worker = PipelineWorker(
        pipeline, params=PipelineParams(enable_metrics=True), observers=[monitor]
    )
    runner = WorkerRunner(handle_sigint=True)
    await runner.add_workers(worker)   # async! without await the worker never starts

    # The saved greeting goes straight to the speaker (it's already audio).
    await worker.queue_frames([OutputAudioRawFrame(
        audio=greeting_pcm, sample_rate=SAMPLE_RATE, num_channels=1)])
    try:
        await runner.run()
    finally:                           # print even if the shutdown isn't clean
        print("\n" + monitor.summary(), flush=True)
        print(meter.save_and_report(), flush=True)   # 💰 what this call cost


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--language", default=os.getenv("DEFAULT_LANGUAGE", "en"))
    p.add_argument("--business", default=None,
                   help="business folder under businesses/ (default: DEFAULT_BUSINESS in .env)")
    p.add_argument("--no-tools", action="store_true",
                   help="Phase 3 agent: talk only, no order lookup / cancel / tickets")
    p.add_argument("--debug", action="store_true", help="show all Pipecat logs")
    args = p.parse_args()

    # Pipecat logs a lot. Show only warnings/errors so the turn monitor is
    # readable; --debug shows everything (every frame decision, TTFB metrics).
    sys.stdout.reconfigure(encoding="utf-8")   # emojis + Hindi on Windows terminals
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.debug else "WARNING")
    try:
        asyncio.run(main(args.language, args.business, tools=not args.no_tools))
    except KeyboardInterrupt:
        pass   # a second Ctrl+C: just exit (the recording is already saved as we go)
