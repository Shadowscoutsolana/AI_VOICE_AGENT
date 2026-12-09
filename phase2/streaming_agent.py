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
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

# Reuse Phase 1's prompt + language settings - same agent, new plumbing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase1"))
from languages import get_language  # noqa: E402
from llm import build_system_prompt  # noqa: E402
from call_recorder import create_recorder  # noqa: E402  (same folder as this file)
from call_ender import CallEnder, strip_end_call  # noqa: E402
from hedged_llm import HedgedGoogleLLMService  # noqa: E402
from turn_monitor import TurnMonitor  # noqa: E402

from pipecat.audio.vad.silero import SileroVADAnalyzer  # noqa: E402
from pipecat.audio.vad.vad_analyzer import VADParams  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import WorkerRunner  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.processors.frame_processor import FrameProcessor  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.aggregators.llm_response_universal import (  # noqa: E402
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.cartesia.tts import (  # noqa: E402
    CartesiaTTSService,
    CartesiaTTSSettings,
    GenerationConfig,
)
from pipecat.services.deepgram.stt import DeepgramSTTService, DeepgramSTTSettings  # noqa: E402
from pipecat.services.google.llm import GoogleLLMSettings  # noqa: E402
from pipecat.transports.local.audio import (  # noqa: E402
    LocalAudioTransport,
    LocalAudioTransportParams,
)

load_dotenv()

SNEHA = "6b02ffe5-e3cb-48c0-a023-c72f85953375"


def build_pipeline(
    language: str, audio_in: FrameProcessor, audio_out: FrameProcessor, record: bool = True
) -> Pipeline:
    """
    The agent's processors, with the audio input/output PLUGGED IN from outside:
    the real mic/speaker, a test's fake mic, or (Phase 5) a phone line - same agent.
    record=True saves the call to recordings/call_<time>.wav + .txt for review.
    """
    lang = get_language(language)

    # 📝 Streaming STT: audio goes up a WebSocket continuously while you talk.
    stt = DeepgramSTTService(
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
            system_instruction=build_system_prompt(lang.code),
            temperature=0.4,
            max_tokens=300,
        ),
    )

    # 🔊 Streaming TTS: Cartesia starts speaking as soon as a sentence is complete.
    tts = CartesiaTTSService(
        api_key=os.environ["CARTESIA_API_KEY"],
        settings=CartesiaTTSSettings(
            model=os.getenv("TTS_MODEL", "sonic-3"),
            voice=os.getenv("TTS_VOICE_ID", SNEHA),
            language=lang.tts_language,
            # Speaking pace: 1.0 = Cartesia default, which felt rushed on a
            # support call ("why are you speaking so fast?"). Range 0.6 - 1.5.
            generation_config=GenerationConfig(speed=float(os.getenv("TTS_SPEED", "0.9"))),
        ),
        # Remove [END_CALL] from every piece of text before it's spoken.
        text_transforms=[("*", strip_end_call)],
    )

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
    context = LLMContext()
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(
                stop_secs=float(os.getenv("VAD_STOP_SECS", "0.2")),
            )),
            user_turn_stop_timeout=float(os.getenv("USER_TURN_STOP_TIMEOUT", "1.5")),
        ),
    )

    # 💾 The recorder must sit AFTER audio_out: only there does it see both the
    # caller's audio (flowing down from the mic) and the agent's (played audio).
    recorder = [create_recorder(context)] if record else []

    return Pipeline([
        audio_in,                # 🎤
        stt,                     # 📝
        aggregators.user(),      # 👂 + context
        llm,                     # 🧠
        CallEnder(context, lang.closing_phrases),  # 📴 hang up after the goodbye
        tts,                     # 🔊
        audio_out,               # 🔈
        *recorder,               # 💾 call_<time>.wav (L = caller, R = agent) + .txt
        aggregators.assistant(), # 📝 what the agent actually said -> context
    ])


async def main(language: str) -> None:
    lang = get_language(language)
    print(f"\n📞 Streaming agent (Pipecat) - {lang.name}. Start talking! Ctrl+C to hang up.")
    print("   🎧 Use headphones, or Sneha will hear herself and interrupt herself.\n")

    # 🎤🔈 Mic + speaker on this computer. (Phase 5 swaps this for a phone line.)
    transport = LocalAudioTransport(LocalAudioTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ))
    pipeline = build_pipeline(language, transport.input(), transport.output())

    # 👀 Step 2.3: the turn monitor prints how each of your turns was detected, live.
    monitor = TurnMonitor()

    # enable_metrics -> Pipecat logs each service's TTFB (time to first byte)
    worker = PipelineWorker(
        pipeline, params=PipelineParams(enable_metrics=True), observers=[monitor]
    )
    runner = WorkerRunner(handle_sigint=True)
    await runner.add_workers(worker)   # async! without await the worker never starts
    try:
        await runner.run()
    finally:                           # print even if the shutdown isn't clean
        print("\n" + monitor.summary(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--language", default=os.getenv("DEFAULT_LANGUAGE", "en"))
    p.add_argument("--debug", action="store_true", help="show all Pipecat logs")
    args = p.parse_args()

    # Pipecat logs a lot. Show only warnings/errors so the turn monitor is
    # readable; --debug shows everything (every frame decision, TTFB metrics).
    sys.stdout.reconfigure(encoding="utf-8")   # emojis + Hindi on Windows terminals
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.debug else "WARNING")
    try:
        asyncio.run(main(args.language))
    except KeyboardInterrupt:
        pass   # a second Ctrl+C: just exit (the recording is already saved as we go)
