"""
audio_io.py - Phase 1, Step 1.1: microphone recording & speaker playback

Concept recap:
  Audio = a long list of numbers (samples).
  SAMPLE_RATE  = how many numbers per second   (16000 -> standard for speech)
  int16        = each number is -32768..32767  ("16-bit PCM")
  CHANNELS = 1 = mono (one list, enough for voice)

The functions here (record / play / save_wav / load_wav) are reused by
later steps, so the rest of the pipeline never touches sounddevice directly.

Run the self-test from the project root:
    python phase1/audio_io.py
"""

import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000      # samples per second
CHANNELS = 1              # mono
DTYPE = "int16"           # 16-bit PCM - the format Deepgram & most speech APIs expect

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"  # git-ignored


def record(seconds: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Record from the default microphone. Returns a 1-D int16 array of samples."""
    frames = int(seconds * sample_rate)                 # total samples to capture
    audio = sd.rec(frames, samplerate=sample_rate, channels=CHANNELS, dtype=DTYPE)
    sd.wait()                                           # block until recording finishes
    return audio.flatten()                              # shape (frames, 1) -> (frames,)


# Sound passes through the audio driver's buffer (~100-200 ms) before reaching the
# speaker. sd.wait() returns when Python has HANDED OVER the last sample, and closing
# the stream discards whatever is still in that buffer - cutting off the last word.
# Padding with silence means the silence gets cut instead of speech.
# Lead-in padding helps devices (e.g. Bluetooth) that clip the start while waking up.
PLAY_PAD_START_S = 0.1
PLAY_PAD_END_S = 0.3


def play(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Play samples through the default speaker and wait until done."""
    start = np.zeros(int(PLAY_PAD_START_S * sample_rate), dtype=audio.dtype)
    end = np.zeros(int(PLAY_PAD_END_S * sample_rate), dtype=audio.dtype)
    sd.play(np.concatenate([start, audio, end]), samplerate=sample_rate)
    sd.wait()


def save_wav(audio: np.ndarray, path: Path, sample_rate: int = SAMPLE_RATE) -> Path:
    """Save int16 samples as a .wav file (a small header + the raw numbers)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)            # 2 bytes = 16 bits per sample
        wf.setframerate(sample_rate)
        wf.writeframes(audio.astype(np.int16).tobytes())
    return path


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a .wav file back into (samples, sample_rate)."""
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return data, rate


def loudness(audio: np.ndarray) -> tuple[float, int]:
    """
    Two simple volume measures:
      RMS  (root-mean-square) = average energy -> "how loud overall"
      peak = biggest single sample          -> did we clip (hit 32767)?
    """
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    peak = int(np.max(np.abs(audio.astype(np.int32))))
    return rms, peak


def _self_test(seconds: float = 5.0, rate: int = SAMPLE_RATE) -> None:
    in_dev, out_dev = sd.default.device
    print(f"Mic   : {sd.query_devices(in_dev)['name']}")
    print(f"Speaker: {sd.query_devices(out_dev)['name']}")
    print(f"Format: {rate} Hz, {CHANNELS} channel, {DTYPE}  "
          f"(captures sound up to {rate // 2:,} Hz)\n")

    for n in (3, 2, 1):
        print(f"Recording in {n}...", end="\r")
        time.sleep(1)
    print(f"🎤 Speak now! ({seconds:.0f} seconds)            ")

    t0 = time.perf_counter()
    audio = record(seconds, rate)
    rec_time = time.perf_counter() - t0

    rms, peak = loudness(audio)
    print(f"✅ Captured {audio.size:,} samples in {rec_time:.2f}s "
          f"(= {seconds:.0f}s x {rate:,} samples/s)")
    print(f"   Loudness: RMS={rms:.0f}  peak={peak} / 32767")
    if rms < 100:
        print("   ⚠️  Very quiet - is the mic muted or the wrong device?")
    elif peak >= 32000:
        print("   ⚠️  Clipping - you're too close/loud; audio may sound distorted")
    else:
        print("   👍 Level looks good")

    path = save_wav(audio, RECORDINGS_DIR / f"test_recording_{rate}.wav", rate)
    print(f"💾 Saved: {path}  ({path.stat().st_size:,} bytes)")

    print("🎧 Playing it back...")
    play(audio, rate)
    print("Done! Did you hear yourself clearly?")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Record & play back to test mic/speaker.")
    parser.add_argument("--rate", type=int, default=SAMPLE_RATE,
                        help="sample rate in Hz (16000 = speech/STT, 48000 = high quality)")
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    _self_test(args.seconds, args.rate)
