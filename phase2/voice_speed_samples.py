"""
voice_speed_samples.py - hear Sneha at different speaking speeds, side by side

Speed is a feeling, not a number: 1.0 felt "too fast" on a support call, 0.9 felt
"too slow". This plays the SAME sentence at each speed so you can compare by ear,
then you put the winner in .env as TTS_SPEED.

Clips are also saved to recordings/speed_<value>.wav to replay later.

Run from the project root:
    python phase2/voice_speed_samples.py
    python phase2/voice_speed_samples.py --speeds 0.95,1.0,1.05 --language hi
"""

import argparse
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase1"))
from audio_io import play  # noqa: E402
from tts import synthesize  # noqa: E402

SENTENCES = {
    "en": "Ah, I see. I actually don't have access to order details on this call, "
          "so you'll need to reach out to our support team another way to check on that.",
    "hi": "अच्छा, समझ गई। इस call पर मेरे पास order की details नहीं हैं, "
          "तो इसके लिए आपको हमारी support team से किसी दूसरे तरीके से contact करना होगा।",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--speeds", default="0.9,0.95,1.0,1.05")
    p.add_argument("--language", default="en", choices=SENTENCES)
    p.add_argument("--no-play", action="store_true", help="only save the clips")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    out_dir = ROOT / "recordings"
    out_dir.mkdir(exist_ok=True)
    text = SENTENCES[args.language]
    print(f'🗣  "{text}"\n')

    for speed in (float(s) for s in args.speeds.split(",")):
        speech = synthesize(text, language=args.language, speed=speed)
        path = out_dir / f"speed_{speed:.2f}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(speech.sample_rate)
            w.writeframes(speech.audio.tobytes())
        words = len(text.split())
        wpm = words / speech.seconds * 60
        print(f"▶  speed {speed:.2f}: {speech.seconds:4.1f} s  (~{wpm:.0f} words/min)  -> {path.name}")
        if not args.no_play:
            play(speech.audio, speech.sample_rate)

    print("\nPick the one that sounds most natural, then set it in .env:  TTS_SPEED=<value>")


if __name__ == "__main__":
    main()
