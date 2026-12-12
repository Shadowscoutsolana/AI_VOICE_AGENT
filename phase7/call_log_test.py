"""call_log_test.py - Phase 7.1: the call log in plain Python (no LLM, no voice, free).

    python phase7/call_log_test.py

Uses a temporary database, so logs/calls.db is never touched.
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "phase7"), str(ROOT / "phase2")]
sys.stdout.reconfigure(encoding="utf-8")

from call_log import (CallRecord, call_detail, log_call, mask_number, outcome_of,  # noqa: E402
                      recent_calls, tool_events, totals)
from call_recorder import transcript_entries  # noqa: E402

passed = failed = 0


def check(name: str, ok) -> None:
    global passed, failed
    print(("✅ " if ok else "❌ ") + name)
    passed, failed = passed + bool(ok), failed + (not ok)


def tool_call(cid, name, args):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def tool_result(cid, result):
    return {"role": "tool", "tool_call_id": cid, "content": json.dumps(result)}


# A call shaped like Pipecat's context (the live Exotel call of 2026-12-12, shortened)
MESSAGES = [
    {"role": "system", "content": "You are Sneha..."},
    {"role": "assistant", "content": "Hi, thanks for calling Saffron Lane! ..."},
    {"role": "user", "content": "Cancel order 52710468."},
    tool_call("a", "check_order_status", {"order_number": "52710468"}),
    tool_result("a", {"ok": True, "status": "placed"}),
    {"role": "assistant", "content": "Just to confirm... last four digits?"},
    {"role": "user", "content": "1234."},
    tool_call("b", "cancel_order", {"order_number": "52710468", "phone_last4": "1234"}),
    tool_result("b", {"ok": False, "error": "phone_mismatch"}),
    {"role": "assistant", "content": "Those digits don't match."},
    {"role": "user", "content": "0101"},
    tool_call("c", "cancel_order", {"order_number": "52710468", "phone_last4": "0101"}),
    tool_result("c", {"ok": True, "status": "cancelled"}),
    object(),                                     # a Gemini thought-signature entry
    {"role": "assistant", "content": "Done! Anything else? [END_CALL]"},
]

print("— reading the conversation —")
events = tool_events(MESSAGES)
check("3 tool calls found, in order",
      [e["name"] for e in events] == ["check_order_status", "cancel_order", "cancel_order"])
check("results matched to calls (ok / error)",
      [(e["ok"], e["error"]) for e in events] == [(True, None), (False, "phone_mismatch"), (True, None)])
check("detail is short ('status cancelled')", events[2]["detail"] == "status cancelled")
check("outcome = cancelled (the lookup doesn't count next to it)", outcome_of(events) == "cancelled")
check("only a lookup -> 'order lookup'", outcome_of(events[:1]) == "order lookup")
check("no tools -> 'talk only'", outcome_of([]) == "talk only")
check("failed actions don't count", outcome_of(events[1:2]) == "talk only")
entries = transcript_entries(MESSAGES)
check("transcript: system prompt left out, [END_CALL] removed",
      entries[0]["who"] == "agent" and entries[-1]["text"] == "Done! Anything else?")
check("transcript: tool calls and results included",
      sum(e["who"] == "tool" for e in entries) == 3 and sum(e["who"] == "result" for e in entries) == 3)
check("caller number stored as last 4 only: '+919811122233' -> '…2233'",
      mask_number("+919811122233") == "…2233" and mask_number(None) is None)

print("— writing and reading the database —")
db = Path(tempfile.mkdtemp(dir=ROOT / ".tmp")) / "calls.db"
check("empty database -> no calls, zero totals", recent_calls(db_path=db) == []
      and totals(db) ["calls"] == 0)
rec = CallRecord(started_at="2026-12-12T03:04:55", duration_s=161.2, channel="exotel",
                 business="saffron_lane", language="en", caller="+919811122233",
                 waits=[1.4, 2.1, 3.48], llm_waits=[0.7, 1.1], detections=[0.5, 0.6],
                 messages=MESSAGES, transcript=entries, ended_by="goodbye",
                 voice_chars=1211, voice_cost_rupees=3.633, recording="call_x.wav")
first = log_call(rec, db)
second = log_call(CallRecord(**{**rec.__dict__, "messages": [], "transcript": [],
                                "waits": [2.0], "channel": "browser", "caller": None}), db)
calls = recent_calls(db_path=db)
check("two calls, newest first", [c["id"] for c in calls] == [second, first])
c = call_detail(first, db)
check("row: averages, worst wait, cost rounded",
      c["replies"] == 3 and abs(c["avg_wait_s"] - 2.327) < 0.01 and c["worst_wait_s"] == 3.48
      and c["voice_cost_rupees"] == 3.63)
check("row: caller masked, outcome, ended_by, recording",
      c["caller"] == "…2233" and c["outcome"] == "cancelled" and c["ended_by"] == "goodbye"
      and c["recording"] == "call_x.wav")
check("row: transcript and tools come back as lists",
      isinstance(c["transcript"], list) and len(c["tools"]) == 3)
check("the full phone number is nowhere in the database",
      "9811122233" not in db.read_bytes().decode("utf-8", "ignore"))
t = totals(db)
check(f"totals: 2 calls, avg wait per reply {t['avg_wait_s']:.2f}s, 1 with an action",
      t["calls"] == 2 and abs(t["avg_wait_s"] - (1.4 + 2.1 + 3.48 + 2.0) / 4) < 0.01
      and t["resolved_with_action"] == 1)
check("unknown call id -> None", call_detail(999, db) is None)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
