"""
call_recorder.py - Phase 2: save every call so it can be reviewed afterwards

Two files per call, in recordings/:
    call_<time>.wav  STEREO: LEFT = caller (mic), RIGHT = agent (Sneha)
                     Separate channels -> each side can be transcribed on its own,
                     and you can hear exactly when someone interrupted.
    call_<time>.txt  the conversation as the LLM saw it (what it "heard" and said)

How it works: Pipecat's AudioBufferProcessor sits AFTER transport.output(), so
it sees both directions of audio frames flowing past:
    InputAudioRawFrame  (mic)     -> user buffer
    OutputAudioRawFrame (speaker) -> agent buffer
It pads silence so both tracks stay in sync. When the call ends (EndFrame, or
CancelFrame on Ctrl+C) it hands us the two buffers and we write the WAV.

Real calls contain personal data. Phase 8 adds consent + retention rules;
for now recordings stay on this computer and are git-ignored.
"""

import wave
from datetime import datetime
from pathlib import Path

from loguru import logger
from pipecat.audio.utils import interleave_stereo_audio
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"


def _message_text(content) -> str:
    """Context messages hold either a plain string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def save_transcript(context: LLMContext, path: Path) -> None:
    names = {"user": "👤 Caller", "assistant": "🤖 Agent"}
    lines = []
    for msg in context.get_messages():
        if not isinstance(msg, dict) or msg.get("role") not in names:
            continue  # skip system prompt / tool messages
        lines.append(f"{names[msg['role']]}: {_message_text(msg.get('content', '')).strip()}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_recorder(context: LLMContext) -> AudioBufferProcessor:
    """A processor that records the whole call; place it right after transport.output()."""
    RECORDINGS_DIR.mkdir(exist_ok=True)
    stem = RECORDINGS_DIR / f"call_{datetime.now():%Y%m%d_%H%M%S}"

    recorder = AudioBufferProcessor(num_channels=2, auto_start_recording=True)

    @recorder.event_handler("on_track_audio_data")
    async def on_tracks(proc, user_audio: bytes, agent_audio: bytes, sample_rate: int, _channels: int):
        stereo = interleave_stereo_audio(user_audio, agent_audio)
        with wave.open(str(stem.with_suffix(".wav")), "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)          # int16
            f.setframerate(sample_rate)
            f.writeframes(stereo)
        save_transcript(context, stem.with_suffix(".txt"))
        seconds = len(stereo) / (sample_rate * 2 * 2)
        logger.info(f"💾 Call saved: {stem.name}.wav ({seconds:.0f}s) + {stem.name}.txt")

    return recorder
