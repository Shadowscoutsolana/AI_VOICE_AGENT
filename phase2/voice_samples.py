"""
voice_samples.py - hear several Sarvam voices side by side, then pick Sneha's

Each voice says the same short English line and Hindi line. Clips are saved to
recordings/voices/<voice>_<lang>.wav - replaying them later is FREE; only
making them costs credits (the script prints the cost and adds it to the meter).

Run from the project root:
    python phase2/voice_samples.py --make ritu,priya,neha,kavya   # costs ~₹1.80
    python phase2/voice_samples.py --play                         # free: replay saved clips

Then put the winner in .env:  SARVAM_SPEAKER=<voice>
"""

import argparse
import sys
import wave
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase1"))
from languages import get_language  # noqa: E402
import voice  # noqa: E402

OUT = ROOT / "recordings" / "voices"
LINES = {
    "en": "Hi, I'm Sneha. Oh no, I'm sorry your order is late. Let me see how I can help.",
    "hi": "नमस्ते, मैं Sneha हूँ। आपका order late है, उसके लिए माफ़ी चाहती हूँ। बताइए, मैं कैसे help करूँ?",
}


def save(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(voice.SAMPLE_RATE)
        w.writeframes(pcm)


def play_all() -> None:
    from audio_io import play
    clips = sorted(OUT.glob("*.wav"))
    if not clips:
        print("No clips yet - run with --make first.")
    for clip in clips:
        with wave.open(str(clip)) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            rate = w.getframerate()
        print(f"▶  {clip.stem}")
        play(audio, rate)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--make", help="comma-separated voices to synthesize (costs credits)")
    p.add_argument("--play", action="store_true", help="replay saved clips (free)")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.make:
        OUT.mkdir(parents=True, exist_ok=True)
        chars = 0
        for name in args.make.split(","):
            for code, text in LINES.items():
                path = OUT / f"{name}_{code}.wav"
                if path.exists():
                    print(f"   {path.name} already made - skipped (free)")
                    continue
                pcm = voice.synthesize_once(text, get_language(code), speaker=name)
                save(path, pcm)
                chars += len(text)
                print(f"✅ {path.name}  ({len(pcm) / 2 / voice.SAMPLE_RATE:.1f} s)")
        if chars:
            voice.add_to_total("sarvam", chars)
            m = voice.CreditMeter("sarvam")
            print(f"\n💰 spent {chars} chars ≈ ₹{m.cost(chars):.2f}")
    if args.play:
        play_all()


if __name__ == "__main__":
    main()
