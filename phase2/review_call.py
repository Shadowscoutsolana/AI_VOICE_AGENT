"""
review_call.py - Phase 2: turn a recorded call into a timeline we can debug

The recording is stereo (LEFT = caller, RIGHT = agent), so Deepgram can
transcribe each side SEPARATELY (multichannel=true) with timestamps for every
utterance. Merging the two sides by time gives:

    [  3.2s -  4.9s] 👤 Caller: Hello, I want to check my order.
                      ⏱ agent replied after 0.9s
    [  5.8s -  9.1s] 🤖 Agent:  Sure! Can I know your name?
                      ⚡ caller started talking over the agent (barge-in)

Gap = agent start - caller end = what the caller FELT as waiting time
(the most honest latency number: measured from the real audio, not from logs).

Run from the project root:
    python phase2/review_call.py                       # newest call in recordings/
    python phase2/review_call.py recordings/call_X.wav
    python phase2/review_call.py --language hi         # Hindi / Hinglish call
"""

import argparse
import os
import sys
import wave
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"
SPEAKERS = {0: "👤 Caller", 1: "🤖 Agent "}   # channel 0 = left, 1 = right


def newest_call() -> Path:
    calls = sorted(RECORDINGS_DIR.glob("call_*.wav"), key=lambda p: p.stat().st_mtime)
    if not calls:
        sys.exit("No call recordings yet - run phase2/streaming_agent.py first.")
    return calls[-1]


def transcribe_both_sides(path: Path, language: str) -> list[dict]:
    """Returns utterances [{channel, start, end, text}] from both channels, sorted by time."""
    with wave.open(str(path), "rb") as f:
        if f.getnchannels() != 2:
            sys.exit(f"{path.name} is not a stereo call recording.")
        rate, frames = f.getframerate(), f.readframes(f.getnframes())

    r = httpx.post(
        "https://api.deepgram.com/v1/listen",
        params={
            "model": os.getenv("STT_MODEL", "nova-3"),
            "language": language,
            "smart_format": "true",
            "multichannel": "true",   # transcribe left and right separately
            "utterances": "true",     # split into phrases with start/end times
            "encoding": "linear16", "sample_rate": str(rate), "channels": "2",
        },
        content=frames,
        headers={"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}",
                 "Content-Type": "audio/raw"},
        timeout=120,
    )
    r.raise_for_status()
    utts = r.json()["results"].get("utterances", [])
    return sorted(
        ({"channel": u["channel"], "start": u["start"], "end": u["end"],
          "text": u["transcript"]} for u in utts),
        key=lambda u: u["start"],
    )


def print_timeline(utts: list[dict]) -> None:
    waits = []
    prev = None
    for u in utts:
        if prev and prev["channel"] != u["channel"]:
            gap = u["start"] - prev["end"]
            if gap < 0:
                who = "caller" if u["channel"] == 0 else "agent"
                print(f"{'':20}⚡ {who} started talking over the other ({-gap:.1f}s overlap)")
            elif u["channel"] == 1:
                waits.append(gap)
                print(f"{'':20}⏱ agent replied after {gap:.1f}s")
        print(f"[{u['start']:6.1f}s - {u['end']:6.1f}s] {SPEAKERS[u['channel']]}: {u['text']}")
        prev = u

    if waits:
        print(f"\n⏱ Caller waited: avg {sum(waits)/len(waits):.1f}s, "
              f"best {min(waits):.1f}s, worst {max(waits):.1f}s  ({len(waits)} replies)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", help="call_*.wav (default: newest)")
    p.add_argument("--language", default="en", help="en | hi (hi uses Deepgram 'multi')")
    args = p.parse_args()

    path = Path(args.file) if args.file else newest_call()
    language = args.language   # "hi" for Hindi calls (see phase1/languages.py)
    print(f"📼 {path.name}\n")
    print_timeline(transcribe_both_sides(path, language))

    txt = path.with_suffix(".txt")
    if txt.exists():
        print(f"\n🧠 What the LLM heard/said ({txt.name}):")
        print(txt.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")   # emojis + Hindi on Windows terminals
    main()
