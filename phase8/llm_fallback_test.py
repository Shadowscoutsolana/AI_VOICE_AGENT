"""
llm_fallback_test.py - Phase 8.1: backup LLM routes + the sorry line, offline.

No real Gemini request is sent: each route's _stream_content() is replaced by a
fake that answers, stalls or fails with a real google-genai error object.

    python phase8/llm_fallback_test.py
"""

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase2"))

from google.genai import errors as genai_errors  # noqa: E402
from google.genai import types as genai_types  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.services.google.llm import GoogleLLMSettings  # noqa: E402

from hedged_llm import END_CALL, HedgedGoogleLLMService, rest_seconds  # noqa: E402

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    passed += ok
    failed += not ok
    print(f"{'✅' if ok else '❌'} {name}{'' if ok else '  -> ' + str(detail)}")


def quota_error(per_day=False):
    quota = "GenerateRequestsPerDayPerProjectPerModel" if per_day else "PerMinute"
    return genai_errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                    "message": f"Quota exceeded {quota}"}})


def chunk(text):
    return genai_types.GenerateContentResponse(candidates=[genai_types.Candidate(
        content=genai_types.Content(role="model", parts=[genai_types.Part(text=text)]))])


def fake(behaviour, calls, label):
    """behaviour: 'ok' | 'stall' | an exception instance."""
    async def _stream_content(context):
        calls.append(label)
        async def gen():
            if behaviour == "stall":
                await asyncio.sleep(60)
            if isinstance(behaviour, BaseException):
                raise behaviour
            yield chunk(f"answer from {label}")
        return gen()
    return _stream_content


def make(behaviours, failure_text="Sorry, technical problem.", give_up=20.0):
    llm = HedgedGoogleLLMService(
        api_key="fake-key", settings=GoogleLLMSettings(model="primary-model"),
        fallback_models=["backup-model"], backup_api_key="fake-key-2",
        failure_text=failure_text, hedge_after=(0.2, 0.4), give_up_secs=give_up)
    calls = []
    for route, b in zip(llm.routes, behaviours):
        route.service._stream_content = fake(b, calls, route.label)
    return llm, calls


async def first_text(llm):
    out = []
    async for c in llm._stream_response(LLMContext()):
        out.append(c.candidates[0].content.parts[0].text)
    return " ".join(out)


async def main():
    llm, _ = make(["ok"] * 4)
    check("4 routes: primary, backup model, both again with the backup key",
          [r.label for r in llm.routes] == ["primary-model", "backup-model",
                                            "primary-model (backup key)", "backup-model (backup key)"],
          [r.label for r in llm.routes])

    check("quota (per minute) -> rest 60 s", rest_seconds(quota_error()) == 60)
    check("quota (per day) -> rest 1 h", rest_seconds(quota_error(True)) == 3600)
    check("bad key -> rest for good", rest_seconds(genai_errors.ClientError(
        403, {"error": {"message": "denied"}})) == float("inf"))
    check("network blip -> not the route's fault", rest_seconds(ConnectionError()) is None)

    # 1. normal: one request, primary answers
    llm, calls = make(["ok", "ok", "ok", "ok"])
    text = await first_text(llm)
    check("normal turn: primary answers with ONE request",
          text == "answer from primary-model" and calls == ["primary-model"], (text, calls))

    # 2. primary out of quota -> backup model answers at once; next turn skips primary
    llm, calls = make([quota_error(), "ok", "ok", "ok"])
    t = time.perf_counter()
    text = await first_text(llm)
    took = time.perf_counter() - t
    check("primary 429 -> backup model answers (no hedge wait)",
          text == "answer from backup-model" and took < 0.15, (text, round(took, 2)))
    calls.clear()
    text = await first_text(llm)
    check("next turn goes straight to the backup (primary resting)",
          calls == ["backup-model"], calls)
    llm.routes[0].resting_until = 0           # pretend the minute is over
    llm.routes[0].service._stream_content = fake("ok", calls, "primary-model")
    calls.clear()
    text = await first_text(llm)
    check("after the rest, back to the primary", calls == ["primary-model"], calls)

    # 3. both models out of quota on key 1 -> backup key answers
    llm, calls = make([quota_error(True), quota_error(), "ok", "ok"])
    text = await first_text(llm)
    check("both models refused -> backup KEY answers",
          text == "answer from primary-model (backup key)", (text, calls))

    # 4. stuck primary -> hedge still works (and uses the same, healthy route)
    llm, calls = make(["stall", "ok", "ok", "ok"])
    llm.routes[0].service._stream_content = None
    stuck = {"n": 0}

    async def first_stalls(context):
        stuck["n"] += 1
        calls.append("primary-model")
        n = stuck["n"]

        async def gen():
            if n == 1:
                await asyncio.sleep(60)
            yield chunk(f"answer {n} from primary-model")
        return gen()
    llm.routes[0].service._stream_content = first_stalls
    text = await first_text(llm)
    check("stalled request -> hedge request 2 wins on the same route",
          text == "answer 2 from primary-model" and calls == ["primary-model"] * 2, (text, calls))

    # 5. everything refuses -> sorry line + [END_CALL]
    llm, calls = make([quota_error(), quota_error(), quota_error(), quota_error()])
    text = await first_text(llm)
    check("no route answers -> sorry line + END_CALL",
          text == f"Sorry, technical problem. {END_CALL}" and llm.gave_up, text)
    calls.clear()
    text = await first_text(llm)
    check("...and while all rest, no request is sent at all",
          calls == [] and END_CALL in text, (calls, text))

    # 6. network blips: same route retried, at most 4 requests, then sorry
    llm, calls = make([ConnectionError("reset")] * 4)
    text = await first_text(llm)
    check("network errors: retried (max 4 requests) then sorry",
          END_CALL in text and len(calls) == 4, (text, calls))

    # 7. everything stalls -> give up at the limit, then sorry
    llm, calls = make(["stall"] * 4, give_up=0.8)
    t = time.perf_counter()
    text = await first_text(llm)
    took = time.perf_counter() - t
    check("all stuck -> sorry at the give-up limit", END_CALL in text and 0.7 < took < 1.2,
          (text, round(took, 2)))

    # 8. without failure_text: the old behaviour (error raised -> Pipecat logs it)
    llm, calls = make([quota_error()] * 4, failure_text="")
    try:
        await first_text(llm)
        check("no sorry text configured -> error raised as before", False, "no error")
    except genai_errors.ClientError:
        check("no sorry text configured -> error raised as before", True)

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
