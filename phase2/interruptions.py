"""
interruptions.py - Phase 2, Step 2.5: when may the caller cut Sneha off?

People talk over each other in two very different ways:

    "Wait, that's not my order!"     -> a REAL interruption: stop and listen
    "mm-hmm" / "yeah" / *cough*      -> "I'm listening, go on": KEEP talking

Pipecat's default stops the bot on ANY sound the VAD calls speech. In live tests
a cough, an "mm-hmm" and a "yeah" all cut Sneha off; Deepgram then heard no real
words, the turn was empty, and Sneha improvised "sorry, I got cut off - could
you repeat?". Sounded broken.

The rule we use instead (decided on WORDS, so it waits for Deepgram's interim
transcript - about 0.3-0.5 s after you start talking):

  while Sneha is speaking, she stops only if you say
    - a STOP word ("stop", "wait", "hold on", "no", "रुको", ...), or
    - at least MIN_WORDS real words that aren't backchannels ("mm-hmm", "okay", "haan")
  while she is NOT speaking, any single word starts your turn (as before)

Coughs and noise are never transcribed as real words (or as one stray word, like
"10."), so they can't stop her. Word lists live in languages.py, per language.

Built on Pipecat's MinWordsUserTurnStartStrategy: same frames, our own word rule.
"""

import os
import re

from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy

MIN_WORDS = int(os.getenv("INTERRUPT_MIN_WORDS", "2"))


def _words(text: str) -> list[str]:
    """'Mm-hmm, okay!' -> ['mm-hmm', 'okay'].  Split on spaces + punctuation, NOT on
    regex \\w: Python's \\w doesn't count Devanagari vowel signs (ा, ्) as letters,
    which would cut 'अच्छा' into pieces."""
    return re.findall(r"[^\s.,!?।;:\"()\[\]]+", text.lower())


def is_real_interruption(text: str, backchannels: frozenset[str],
                         stop_words: frozenset[str], min_words: int = MIN_WORDS) -> bool:
    words = _words(text)
    joined = " ".join(words)
    if any(w in stop_words for w in words) or any(" " in s and s in joined for s in stop_words):
        return True                                   # "stop", "wait", "hold on"
    meaningful = [w for w in words if w not in backchannels]
    return len(meaningful) >= min_words               # "that's wrong", not "mm-hmm okay"


class WordsInterruptStrategy(MinWordsUserTurnStartStrategy):
    def __init__(self, backchannels: tuple[str, ...], stop_words: tuple[str, ...],
                 min_words: int = MIN_WORDS, **kwargs):
        super().__init__(min_words=min_words, use_interim=True, **kwargs)
        self._backchannels = frozenset(w.lower() for w in backchannels)
        self._stop_words = frozenset(w.lower() for w in stop_words)

    async def _handle_transcription(self, frame: TranscriptionFrame | InterimTranscriptionFrame):
        if self._bot_speaking:
            trigger = is_real_interruption(frame.text, self._backchannels,
                                           self._stop_words, self._min_words)
        else:
            trigger = len(_words(frame.text)) >= 1    # Sneha is quiet: any word is your turn
        if trigger:
            await self.report_user_turn_started()
        else:
            await self.trigger_reset_aggregation()    # drop "mm-hmm" so it isn't sent to the LLM
