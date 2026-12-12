"""call_log.py - Phase 7.1: every call becomes ONE row in a database.

Until now a call left a .wav, a .txt and some lines in the terminal. A support team
needs the numbers in one place: how many calls, how fast Sneha answered, what she did
(cancelled / ticket / callback), how calls ended, what they cost. So when a call ends,
the phone server collects:

    the turn monitor   -> replies, waits (you stopped -> Sneha audible), LLM time
    the conversation   -> transcript, every tool call and its result -> the outcome
    the credit meter   -> voice characters and rupees
    how it ended       -> goodbye / silence / time limit / caller hung up

and writes one row to logs/calls.db (SQLite again - one file, no server; git-ignored,
it holds caller data). The dashboard (7.2) reads it.

Privacy: only the LAST 4 DIGITS of the caller's number are stored here ("…3210").
"""

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from pipecat.frames.frames import EndWorkerFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("CALL_LOG_DB", str(ROOT / "logs" / "calls.db")))   # tests: a temp file

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id                INTEGER PRIMARY KEY,
    started_at        TEXT NOT NULL,       -- 2026-12-12T03:04:55
    duration_s        REAL NOT NULL,
    channel           TEXT NOT NULL,       -- browser / exotel
    business          TEXT NOT NULL,
    language          TEXT NOT NULL,
    caller            TEXT,                -- "…3210" (last 4 digits only) or NULL
    replies           INTEGER NOT NULL,
    avg_wait_s        REAL,                -- caller stopped talking -> Sneha audible
    worst_wait_s      REAL,
    avg_llm_s         REAL,                -- turn ended -> Gemini's first word
    avg_turn_detect_s REAL,                -- caller stopped -> turn ended
    tools             TEXT NOT NULL,       -- JSON: [{"name", "ok", "error", "detail"}]
    outcome           TEXT NOT NULL,       -- "cancelled, callback" / "talk only"
    ended_by          TEXT NOT NULL,       -- goodbye / silence / time limit / caller hung up
    voice_chars       INTEGER NOT NULL,
    voice_cost_rupees REAL NOT NULL,
    recording         TEXT,                -- recordings/<file>.wav
    transcript        TEXT NOT NULL        -- JSON: [{"who": caller/agent/tool, "text"}]
);
"""

# EndWorkerFrame reasons used by our processors -> words for the dashboard
END_REASONS = {"call finished": "goodbye", "caller silent": "silence",
               "call time limit": "time limit"}
# A successful tool call -> what happened on the call
OUTCOMES = {"cancel_order": "cancelled", "create_support_ticket": "ticket",
            "request_callback": "callback", "check_order_status": "order lookup"}


class EndReason(BaseObserver):
    """Watches the pipeline for the frame that ends the call and remembers WHY
    (CallEnder: "call finished", SilenceHandler: "caller silent", time limit)."""

    def __init__(self):
        super().__init__()
        self.reason: str | None = None

    async def on_push_frame(self, data: FramePushed):
        if self.reason is None and isinstance(data.frame, EndWorkerFrame):
            raw = getattr(data.frame, "reason", None) or "ended"
            self.reason = END_REASONS.get(raw, raw)


def _text(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def tool_events(messages) -> list[dict]:
    """Every tool call in the conversation with its result: name, ok, error, and one
    short detail (ticket number, status...) - never the caller's phone number."""
    calls: dict[str, dict] = {}
    order: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for call in msg.get("tool_calls") or []:
            cid = call.get("id") or str(len(order))
            calls[cid] = {"name": call.get("function", {}).get("name", "?"), "ok": None,
                          "error": None, "detail": ""}
            order.append(cid)
        if msg.get("role") == "tool":
            cid = msg.get("tool_call_id") or (order[-1] if order else "")
            event = calls.get(cid)
            if event is None:
                continue
            try:
                result = json.loads(_text(msg.get("content")))
            except (TypeError, ValueError):
                result = {}
            event["ok"] = bool(result.get("ok"))
            event["error"] = result.get("error")
            event["detail"] = next((f"{k} {result[k]}" for k in
                                    ("ticket_number", "status", "callback_request")
                                    if k in result), "")
    return [calls[c] for c in order]


def outcome_of(events: list[dict]) -> str:
    done = [OUTCOMES[e["name"]] for e in events if e["ok"] and e["name"] in OUTCOMES]
    # the action that matters most first; a lookup only counts if nothing else happened
    ranked = [o for o in ("cancelled", "ticket", "callback") if o in done]
    if not ranked and "order lookup" in done:
        ranked = ["order lookup"]
    return ", ".join(ranked) or "talk only"


def mask_number(number: str | None) -> str | None:
    digits = "".join(ch for ch in str(number or "") if ch.isdigit())
    return f"…{digits[-4:]}" if len(digits) >= 4 else None


@dataclass
class CallRecord:
    started_at: str
    duration_s: float
    channel: str
    business: str
    language: str
    caller: str | None
    waits: list[float]
    llm_waits: list[float]
    detections: list[float]
    messages: list
    transcript: list[dict]
    ended_by: str
    voice_chars: int
    voice_cost_rupees: float
    recording: str | None = None
    tools: list[dict] = field(default_factory=list)


def _avg(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def log_call(rec: CallRecord, db_path: Path = DB_PATH) -> int:
    """Write one finished call. Returns its id (the dashboard's call number)."""
    events = rec.tools or tool_events(rec.messages)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, timeout=5)) as conn, conn:
        conn.executescript(SCHEMA)
        return conn.execute(
            "INSERT INTO calls (started_at, duration_s, channel, business, language, caller, "
            "replies, avg_wait_s, worst_wait_s, avg_llm_s, avg_turn_detect_s, tools, outcome, "
            "ended_by, voice_chars, voice_cost_rupees, recording, transcript) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rec.started_at, round(rec.duration_s, 1), rec.channel, rec.business, rec.language,
             mask_number(rec.caller), len(rec.waits), _avg(rec.waits),
             round(max(rec.waits), 3) if rec.waits else None, _avg(rec.llm_waits),
             _avg(rec.detections), json.dumps(events, ensure_ascii=False), outcome_of(events),
             rec.ended_by, rec.voice_chars, round(rec.voice_cost_rupees, 2), rec.recording,
             json.dumps(rec.transcript, ensure_ascii=False))).lastrowid


# --- reading (the dashboard, 7.2) ----------------------------------------------------
def _rows(sql: str, args=(), db_path: Path = DB_PATH) -> list[dict]:
    if not db_path.exists():
        return []
    with closing(sqlite3.connect(db_path, timeout=5)) as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        return [dict(r) for r in conn.execute(sql, args)]


def recent_calls(limit: int = 50, db_path: Path = DB_PATH) -> list[dict]:
    rows = _rows("SELECT id, started_at, duration_s, channel, business, language, caller, "
                 "replies, avg_wait_s, worst_wait_s, avg_llm_s, outcome, ended_by, "
                 "voice_cost_rupees, tools FROM calls ORDER BY id DESC LIMIT ?", (limit,), db_path)
    for r in rows:
        r["tools"] = json.loads(r["tools"])
    return rows


def call_detail(call_id: int, db_path: Path = DB_PATH) -> dict | None:
    rows = _rows("SELECT * FROM calls WHERE id = ?", (call_id,), db_path)
    if not rows:
        return None
    row = rows[0]
    row["tools"] = json.loads(row["tools"])
    row["transcript"] = json.loads(row["transcript"])
    return row


def totals(db_path: Path = DB_PATH) -> dict:
    """The headline numbers. The average wait is per REPLY (a long call counts more)."""
    rows = _rows("SELECT COUNT(*) AS calls, COALESCE(SUM(duration_s), 0) AS seconds, "
                 "COALESCE(SUM(replies), 0) AS replies, "
                 "SUM(avg_wait_s * replies) / NULLIF(SUM(CASE WHEN avg_wait_s IS NOT NULL "
                 "THEN replies END), 0) AS avg_wait_s, "
                 "COALESCE(SUM(voice_cost_rupees), 0) AS cost, "
                 "SUM(outcome LIKE '%cancelled%' OR outcome LIKE '%ticket%' OR outcome LIKE '%callback%') "
                 "AS resolved_with_action FROM calls", (), db_path)
    return rows[0] if rows else {"calls": 0, "seconds": 0, "replies": 0, "avg_wait_s": None,
                                 "cost": 0, "resolved_with_action": 0}
