"""pronounce_samples.py - hear how the voice says a word, to fix bad pronunciations.

    python phase2/pronounce_samples.py "clothing" "clothes" "cloathing"
    (run it again with the same spellings to replay them - free from the 2nd time)

Each spelling is spoken inside the same short sentence, one after another, so you
can compare by ear. Put the winner in businesses/<id>/profile.yaml, under the language:
    pronunciations:
      en:
        clothing: klohthing
Costs voice credit ONLY the first time a spelling is made (~25 characters each);
replays come from recordings/cache/ for free.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "phase1"), str(ROOT / "phase2")]
load_dotenv(ROOT / ".env")
sys.stdout.reconfigure(encoding="utf-8")

from languages import get_language  # noqa: E402
import voice  # noqa: E402

SENTENCES = {
    "en": "We sell {word} for women, men and kids.",
    "hi": "हम महिलाओं, पुरुषों और बच्चों के लिए {word} बेचते हैं।",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("spellings", nargs="+")
    p.add_argument("--language", default="en")
    p.add_argument("--sentence", default=None, help="must contain {word}")
    p.add_argument("--no-play", action="store_true", help="only make the clips")
    args = p.parse_args()
    lang = get_language(args.language)

    from audio_io import play
    for word in args.spellings:
        text = (args.sentence or SENTENCES[lang.code]).format(word=word)
        pcm, made_now = voice.phrase_audio(text, lang, "pronounce")
        print(f"🔊 {word:15s} \"{text}\"  {'(made now - paid)' if made_now else '(from cache - free)'}")
        if not args.no_play:
            play(np.frombuffer(pcm, dtype=np.int16), voice.SAMPLE_RATE)


if __name__ == "__main__":
    main()
