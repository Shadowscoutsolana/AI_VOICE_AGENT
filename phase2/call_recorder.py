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
It pads silence so both tracks stay in sync.

SAVED AS WE GO, not at the end: every few seconds the buffered audio is
appended to the WAV (whose header is updated each time) and the transcript is
rewritten. So even if the program is killed - terminal closed, crash, a Ctrl+C
that doesn't shut down cleanly - the file holds the call up to the last chunk.
(Lesson learned: the first version only saved on a clean shutdown and lost a call.)

Real calls contain personal data. Phase 8 adds consent + retention rules;
for now recordings stay on this computer and are git-ignored.
"""

import wave
from datetime import datetime
from pathlib import Path

from pipecat.audio.utils import interleave_stereo_audio
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"
RECORD_RATE = 16000     # plenty for speech (phone calls are 8000); keeps files small
FLUSH_SECONDS = 3       # append to disk this often


def _message_text(content) -> str:
    """Context messages hold either a plain string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def transcript_entries(messages) -> list[dict]:
    """The call as a list of {"who": "caller" / "agent" / "tool" / "result", "text"}.
    Used for the .txt file and (Phase 7) the call log / dashboard."""
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue  # skip provider-specific entries (e.g. Gemini thought signatures)
        # Phase 4: a tool call is an assistant message with no words - show the call
        # and its result instead of an empty "🤖 Agent:" line.
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {})
            out.append({"who": "tool", "text": f"{fn.get('name')}({fn.get('arguments', '')})"})
        if msg.get("role") == "tool":
            out.append({"who": "result",
                        "text": _message_text(msg.get('content', '')).strip()[:200]})
        if msg.get("role") not in ("user", "assistant") or msg.get("tool_calls"):
            continue  # skip system prompt / tool messages (shown above)
        text = _message_text(msg.get('content', '')).replace("[END_CALL]", "").strip()  # never spoken
        if text:
            out.append({"who": "caller" if msg["role"] == "user" else "agent", "text": text})
    return out


def save_transcript(context: LLMContext, path: Path) -> None:
    shown = {"caller": "👤 Caller: ", "agent": "🤖 Agent: ", "tool": "   🔧 ", "result": "   ↳ "}
    lines = [shown[e["who"]] + e["text"] for e in transcript_entries(context.get_messages())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_recorder(context: LLMContext) -> AudioBufferProcessor:
    """A processor that records the whole call; place it right after transport.output()."""
    RECORDINGS_DIR.mkdir(exist_ok=True)
    stem = RECORDINGS_DIR / f"call_{datetime.now():%Y%m%d_%H%M%S}"
    wav_path, txt_path = stem.with_suffix(".wav"), stem.with_suffix(".txt")

    recorder = AudioBufferProcessor(
        sample_rate=RECORD_RATE,
        num_channels=2,
        buffer_size=RECORD_RATE * 2 * FLUSH_SECONDS,   # bytes per track (int16 = 2 bytes)
        auto_start_recording=True,
    )
    state = {"wav": None, "seconds": 0.0}
    recorder.wav_name = wav_path.name          # Phase 7: the call log links the recording

    @recorder.event_handler("on_track_audio_data")
    async def on_chunk(proc, user_audio: bytes, agent_audio: bytes, sample_rate: int, _ch: int):
        if state["wav"] is None:              # first chunk: create the file
            w = wave.open(str(wav_path), "wb")
            w.setnchannels(2)
            w.setsampwidth(2)                 # int16
            w.setframerate(sample_rate)
            state["wav"] = w
        stereo = interleave_stereo_audio(user_audio, agent_audio)
        state["wav"].writeframes(stereo)      # appends + rewrites the header's length
        state["wav"]._file.flush()            # push it to disk now, not "eventually"
        state["seconds"] += len(stereo) / (sample_rate * 4)
        save_transcript(context, txt_path)

    @recorder.event_handler("on_recording_stopped")
    async def on_stopped(proc):
        if state["wav"] is not None:
            state["wav"].close()
            state["wav"] = None
            save_transcript(context, txt_path)
            print(f"\n💾 Call saved: recordings/{wav_path.name} "
                  f"({state['seconds']:.0f}s) + .txt", flush=True)

    return recorder
