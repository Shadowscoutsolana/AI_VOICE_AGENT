"""
silence.py - Phase 2, Step 2.6 (piece 1): what Sneha does when the caller goes quiet

Phase 1 had this; the streaming agent didn't. Real calls go quiet all the time:
the caller is looking for an order number, the line dropped, they walked away.

    Sneha finishes speaking -> caller silent for SILENCE_TIMEOUT_SECONDS (8 s)
        -> "Are you still there?"                      (prompt 1)
        -> silent 5 s more -> "Are you still there?"   (prompt 2 = MAX_SILENCE_PROMPTS)
        -> silent 5 s more -> "I think the line is disconnected... have a nice day!" -> 📴
    The 5 s is REPEAT_SILENCE_SECONDS: once she has asked, she doesn't wait the full
    8 s again (the user's choice after the first live test).
    The caller says anything -> the count resets to 0 and the wait back to 8 s.

Who measures the silence? Pipecat's built-in UserIdleController (inside the user
aggregator, switched on by user_idle_timeout). It starts timing when the bot
STOPS speaking and cancels when anyone speaks, then fires "on_user_turn_idle".
We only decide what to SAY.

Both phrases are fixed, so they're synthesized once and replayed from a file
(voice.phrase_audio) - silence costs no voice credits. They're also written to
the conversation memory, so Gemini knows Sneha asked "are you still there?".
"""

import os

from pipecat.frames.frames import EndWorkerFrame, OutputAudioRawFrame, UserIdleTimeoutUpdateFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from voice import SAMPLE_RATE, phrase_audio

SILENCE_TIMEOUT = float(os.getenv("SILENCE_TIMEOUT_SECONDS", "8"))
REPEAT_TIMEOUT = float(os.getenv("REPEAT_SILENCE_SECONDS", "5"))
MAX_PROMPTS = int(os.getenv("MAX_SILENCE_PROMPTS", "2"))


class SilenceHandler:
    def __init__(self, context: LLMContext, lang, max_prompts: int = MAX_PROMPTS):
        self._context = context
        self._max = max_prompts
        self.prompts = 0                       # "still there?" asked since the caller last spoke
        self._still_there = lang.still_there
        self._goodbye = lang.goodbye_silent
        # Made now (before the call), so the call itself never waits for synthesis.
        self._still_there_pcm, _ = phrase_audio(lang.still_there, lang, "still_there")
        self._goodbye_pcm, _ = phrase_audio(lang.goodbye_silent, lang, "goodbye_silent")

    def attach(self, user_aggregator) -> None:
        user_aggregator.add_event_handler("on_user_turn_idle", self._on_idle)
        user_aggregator.add_event_handler("on_user_turn_started", self._on_caller_spoke)

    async def _on_caller_spoke(self, aggregator, *args) -> None:
        if self.prompts:
            print("↩  you're back - silence count reset", flush=True)
            await self._set_wait(aggregator, SILENCE_TIMEOUT)   # back to the normal 8 s
        self.prompts = 0

    async def _on_idle(self, aggregator) -> None:
        waited = SILENCE_TIMEOUT if self.prompts == 0 else REPEAT_TIMEOUT
        if self.prompts < self._max:
            self.prompts += 1
            print(f"🤫  {waited:.0f} s of silence -> \"{self._still_there}\" "
                  f"({self.prompts}/{self._max})", flush=True)
            if self.prompts == 1:
                await self._set_wait(aggregator, REPEAT_TIMEOUT)  # next checks: 5 s
            await self._say(aggregator, self._still_there, self._still_there_pcm)
        else:
            print(f"📵  {waited:.0f} s more silence - saying goodbye and hanging up", flush=True)
            await self._say(aggregator, self._goodbye, self._goodbye_pcm)
            # Queued AFTER the audio: the speaker plays the goodbye, then the call ends.
            await aggregator.push_frame(EndWorkerFrame(reason="caller silent"))

    @staticmethod
    async def _set_wait(aggregator, secs: float) -> None:
        # Pipecat's idle detector lives inside the user aggregator; this frame,
        # fed into it, changes how long it waits from the next silence on.
        await aggregator.queue_frame(UserIdleTimeoutUpdateFrame(timeout=secs))

    async def _say(self, aggregator, text: str, pcm: bytes) -> None:
        self._context.add_message({"role": "assistant", "content": text})
        await aggregator.push_frame(
            OutputAudioRawFrame(audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1))
