"""phone_server.py - Phase 5: Sneha answers calls from the browser and from a real
Indian phone number (Exotel).

Two ways in, ONE agent:

  🌐 browser  GET /  -> web/call.html -> POST /api/offer (WebRTC, free)
  ☎  Exotel   a "Voicebot" step in the Exotel call flow opens wss://<us>/exotel and
              streams the call's audio (8 kHz PCM) both ways

Per call, the SAME Pipecat agent as on the laptop runs (phase2/streaming_agent.py
build_agent). Only the two ends change:
    laptop:   LocalAudioTransport (mic + speaker)
    browser:  SmallWebRTCTransport
    Exotel:   FastAPIWebsocketTransport + ExotelFrameSerializer

Loaded ONCE at startup and shared by every call (the 4.3 lesson: loading the knowledge
base mid-call froze the audio): each business's knowledge base, order store and the
saved greeting audio.

Protection (this server is on the public internet, and every call costs credits):
  - the call link and the Exotel address carry a secret key (DEMO_KEY)
  - At most MAX_CALLS calls at once (free tiers!); more get a polite "busy" message.
  - Phase 8: at most VISITOR_MAX_CALLS calls per visitor per VISITOR_WINDOW_MINUTES
    (browser: by IP address, phone: by caller number) - phase8/limits.py.

Run:   python phase5/run_phone.py     (starts this server + a public tunnel)
"""

import asyncio
from contextlib import asynccontextmanager
import hmac
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in ("phase1", "phase2", "phase3", "phase4", "phase7", "phase8"):
    sys.path.insert(0, str(ROOT / folder))

import uvicorn  # noqa: E402
from fastapi import BackgroundTasks, FastAPI, Request, WebSocket  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from loguru import logger  # noqa: E402

from streaming_agent import build_agent, load_knowledge_base  # noqa: E402  (loads .env)
from business import BusinessError, available_businesses, load_business  # noqa: E402
from languages import get_language  # noqa: E402
from orders import normalize_phone, open_order_store  # noqa: E402
from turn_monitor import TurnMonitor  # noqa: E402
from call_log import (CallRecord, EndReason, call_detail, log_call, mask_number,  # noqa: E402
                      recent_calls, totals)
from call_recorder import transcript_entries  # noqa: E402
from limits import VisitorLimit, visitor_ip, wait_text  # noqa: E402
from voice import SAMPLE_RATE, CreditMeter, greeting_audio, phrase_audio  # noqa: E402

from pipecat.frames.frames import EndWorkerFrame, OutputAudioRawFrame  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import WorkerRunner  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.runner.utils import parse_telephony_websocket  # noqa: E402
from pipecat.serializers.exotel import ExotelFrameSerializer  # noqa: E402
from pipecat.transports.base_transport import TransportParams  # noqa: E402
from pipecat.transports.smallwebrtc.connection import IceServer  # noqa: E402
from pipecat.transports.smallwebrtc.request_handler import (  # noqa: E402
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport  # noqa: E402
from pipecat.transports.websocket.fastapi import (  # noqa: E402
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

PORT = int(os.getenv("PHONE_PORT", "8765"))
MAX_CALLS = int(os.getenv("MAX_CALLS", "2"))
VISITORS = VisitorLimit()       # Phase 8: calls per visitor (VISITOR_MAX_CALLS / ..._MINUTES)
# Phase 5.2 browser calls: if set, the page must carry ?key=<DEMO_KEY> - so a stranger who
# finds the public tunnel address can't spend our API credits.
DEMO_KEY = os.getenv("DEMO_KEY", "").strip()
# Phase 7: the dashboard shows every caller's calls - a DIFFERENT key from the call link,
# which you hand out to people. Empty = no key needed (local use only).
ADMIN_KEY = os.getenv("ADMIN_KEY", "").strip()
EVAL_HISTORY = ROOT / "evals" / "history.jsonl"
# Phase 6 limits - a public demo link must not be able to drain the voice credit:
#   * every call ends politely after CALL_MAX_MINUTES (a normal support call takes 2-4)
#   * once the calls of THIS server run have spent SPEND_LIMIT_RUPEES, new calls are refused
CALL_MAX_SECONDS = float(os.getenv("CALL_MAX_MINUTES", "6")) * 60
SPEND_LIMIT_RUPEES = float(os.getenv("SPEND_LIMIT_RUPEES", "15"))
_spent_rupees = 0.0
WEB = Path(__file__).resolve().parent / "web"
# STUN: lets the browser and this server find a network path to each other (free, Google)
_webrtc = SmallWebRTCRequestHandler(ice_servers=[IceServer(urls="stun:stun.l.google.com:19302")])
# The caller's audio is converted to 16 kHz for us: Silero VAD and smart-turn are
# built for 16 kHz. Our audio leaves at the voice's 24 kHz; on a phone call the
# serializer turns both into Exotel's 8 kHz.
PIPELINE_IN_RATE = 16000


@dataclass
class Line:
    """Everything one business needs to take calls - built once at startup."""
    business: object
    kb: object
    orders: object
    greetings: dict            # language code -> (text, pcm audio)
    time_up: dict              # language code -> pcm audio (Phase 6: the time-limit goodbye)


LINES: dict[str, Line] = {}
_active_calls = 0


# --- startup: load every business once ------------------------------------------------

def load_lines() -> None:
    for business_id in available_businesses():
        business = load_business(business_id)
        print(f"🏢 {business.name}: loading...", flush=True)
        kb = load_knowledge_base(business)
        try:
            orders = open_order_store(business)
        except FileNotFoundError as e:
            print(f"   ⚠ no order database ({e}) - talk only", flush=True)
            orders = None
        greetings, time_up = {}, {}
        for code in business.languages:
            lang = get_language(code)
            text = lang.greeting.format(agent_name=business.agent_name, business_name=business.name)
            pcm, made_now = greeting_audio(text, lang)
            greetings[code] = (text, pcm)
            if made_now:
                print(f"   (greeting [{code}] recorded once: {len(text)} chars)", flush=True)
            time_up[code], made_now = phrase_audio(lang.time_up, lang, "time_up")
            if made_now:
                print(f"   (time-limit goodbye [{code}] recorded once: {len(lang.time_up)} chars)",
                      flush=True)
        LINES[business.id] = Line(business, kb, orders, greetings, time_up)
        numbers = ", ".join(business.phone_numbers) or "none - only reachable as the default"
        print(f"   ☎  numbers: {numbers}", flush=True)


def pick_line(dialed: str) -> Line:
    """Which business is this call for? The DIALED number decides (one engine, many
    businesses). Unknown number -> DEFAULT_BUSINESS from .env."""
    for line in LINES.values():
        if dialed and dialed in line.business.phone_numbers:
            return line
    return LINES[load_business(None).id]


def pick_language(line: Line, asked: str | None) -> str:
    """The caller's language is chosen BEFORE the call (the plan: the platform passes it
    in) - here as ?language=hi in the call link / Exotel address. Default: the business's first language."""
    if asked and asked in line.business.languages:
        return asked
    return line.business.languages[0]


# --- ready-made agents: building one takes ~1.2 s (measured) -------------------------
# Network clients (SSL setup ~0.6 s), the 2 small speech models, the prompt. Done when
# the call arrives, the caller hears that as silence before the greeting. So one SPARE
# agent per business + language waits ready; a call takes it, and the replacement is
# built AFTER that call ends - never during a call, so it can't stall live audio.
_spares: dict[tuple[str, str], tuple[CreditMeter, asyncio.Task]] = {}


def _start_building(line: Line, language: str) -> tuple[CreditMeter, asyncio.Task]:
    meter = CreditMeter()
    task = asyncio.create_task(asyncio.to_thread(      # a thread: the server stays responsive
        build_agent, language, meter=meter, greeting=line.greetings[language][0],
        business=line.business, orders=line.orders, knowledge_base=line.kb))
    return meter, task


def take_agent(line: Line, language: str) -> tuple[CreditMeter, asyncio.Task]:
    spare = _spares.pop((line.business.id, language), None)
    return spare or _start_building(line, language)


def refill_spares() -> None:
    """Build a spare for every business + language that has none (startup / call end)."""
    for line in LINES.values():
        for language in line.business.languages:
            key = (line.business.id, language)
            if key not in _spares:
                _spares[key] = _start_building(line, language)


# --- the web app ----------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app):
    refill_spares()               # server up -> build the first spare agents
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    """For run_phone.py: is the server up AND reachable through the tunnel?"""
    return {"ok": True, "active_calls": _active_calls}


# --- Exotel (Indian cloud telephony): the same agent on an Indian phone number ----------
# In the Exotel call flow, a "Voicebot" step connects the call STRAIGHT to this WebSocket:
#     wss://<public address>/exotel?key=<DEMO_KEY>&language=en
# then a "Hangup" step after it (when Sneha ends the call we close the WebSocket and
# Exotel moves on to that step). The secret key in the address is what keeps strangers
# out. Exotel sends 8 kHz 16-bit PCM; Pipecat's ExotelFrameSerializer converts it both ways.

def exotel_custom_params(raw) -> dict:
    """Exotel's custom_parameters: a dict, a JSON text or 'a=1&b=2' -> dict."""
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    if not raw:
        return {}
    import json
    from urllib.parse import parse_qsl
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items()}
    except (TypeError, ValueError):
        pass
    return dict(parse_qsl(str(raw).lstrip("?")))


@app.websocket("/exotel")
async def exotel_stream(websocket: WebSocket):
    # Live test 2026-12-12: Exotel treats "?key=..&language=.." in the Voicebot URL as
    # CUSTOM PARAMETERS - they may arrive in the URL or inside its "start" message. So:
    # accept, read the start message (10 s at most), then check the key from either place.
    await websocket.accept()
    t_open = time.perf_counter()
    try:
        kind, call = await asyncio.wait_for(parse_telephony_websocket(websocket), 10)
    except Exception:
        print("🚫 /exotel: no valid start message - closing", flush=True)
        await websocket.close()
        return
    if kind != "exotel":
        print(f"🚫 /exotel: not an Exotel stream ({kind}) - closing", flush=True)
        await websocket.close()
        return
    params = {**exotel_custom_params(call.get("custom_parameters")),
              **dict(websocket.query_params)}
    if DEMO_KEY and not hmac.compare_digest(str(params.get("key", "")), DEMO_KEY):
        print(f"🚫 /exotel: wrong or missing key - refused (got parameter names: "
              f"URL {sorted(websocket.query_params)}, start message "
              f"{sorted(exotel_custom_params(call.get('custom_parameters')))})", flush=True)
        await websocket.close()
        return
    caller, dialed = call.get("from") or "?", call.get("to") or ""
    if over_spend_limit() or _active_calls >= MAX_CALLS:
        # Closing hands the call back to Exotel's flow (the Hangup step).
        print(f"📵 Exotel call from {caller}: refused "
              f"({'spend limit' if over_spend_limit() else 'all lines busy'})", flush=True)
        await websocket.close()
        return
    if wait := VISITORS.check(caller if caller != "?" else ""):
        print(f"📵 Exotel call from {mask_number(caller)}: too many calls - refused for "
              f"{wait_text(wait)}", flush=True)
        await websocket.close()
        return
    line = pick_line(dialed)
    language = pick_language(line, params.get("language"))
    meter, agent = take_agent(line, language)
    print(f"☎  Exotel call from {caller} to {dialed or '?'}: {line.business.name}, {language}",
          flush=True)
    transport = FastAPIWebsocketTransport(websocket, FastAPIWebsocketParams(
        audio_in_enabled=True, audio_out_enabled=True, add_wav_header=False,
        serializer=ExotelFrameSerializer(stream_sid=call.stream_id, call_sid=call.call_id)))
    await run_call(transport, line, language, meter, agent,
                   label=f"Exotel call {call.call_id}", t_open=t_open, caller_number=caller)


# --- dashboard (Phase 7.2): what the support team looks at ---------------------------
def _admin_ok(request: Request) -> bool:
    return not ADMIN_KEY or hmac.compare_digest(request.query_params.get("key", ""), ADMIN_KEY)


def _forbidden() -> JSONResponse:
    return JSONResponse({"error": "This page needs the admin key in the link."}, 403)


def _eval_history() -> list[dict]:
    import json
    if not EVAL_HISTORY.exists():
        return []
    runs = []
    for line in EVAL_HISTORY.read_text(encoding="utf-8").splitlines():
        try:
            runs.append(json.loads(line))
        except ValueError:
            continue
    return runs[-30:]


def _support_queue() -> tuple[list[dict], list[dict]]:
    """Open tickets + pending callbacks of every business. Phone numbers masked."""
    tickets, callbacks = [], []
    for line in LINES.values():
        if line.orders is None:
            continue
        for t in line.orders.open_tickets():
            tickets.append({**t, "business": line.business.name, "business_id": line.business.id})
        for c in line.orders.pending_callbacks():
            callbacks.append({"id": c["id"], "business": line.business.name,
                              "business_id": line.business.id,
                              "phone": mask_number(c["phone"]), "order_number": c["order_number"],
                              "reason": c["reason"], "summary": c["summary"],
                              "created_at": c["created_at"]})
    return tickets, callbacks


@app.get("/dashboard")
async def dashboard_page():
    return FileResponse(WEB / "dashboard.html")


@app.get("/api/dashboard")
async def dashboard_data(request: Request):
    if not _admin_ok(request):
        return _forbidden()
    calls = await asyncio.to_thread(recent_calls, 2000)
    tickets, callbacks = await asyncio.to_thread(_support_queue)
    return {"totals": await asyncio.to_thread(totals), "calls": calls,
            "tickets": tickets, "callbacks": callbacks, "evals": _eval_history(),
            "businesses": [{"id": l.business.id, "name": l.business.name,
                            "agent": l.business.agent_name} for l in LINES.values()],
            "active_calls": _active_calls, "spent_this_run": round(_spent_rupees, 2)}


@app.get("/api/calls/{call_id}")
async def call_page_data(call_id: int, request: Request):
    if not _admin_ok(request):
        return _forbidden()
    detail = await asyncio.to_thread(call_detail, call_id)
    return detail or JSONResponse({"error": "no such call"}, 404)


def _find_line(business: str):
    line = LINES.get(business)
    return line if line is not None and line.orders is not None else None


@app.post("/api/callbacks/{business}/{callback_id}/done")
async def callback_done(business: str, callback_id: int, request: Request):
    if not _admin_ok(request):
        return _forbidden()
    line = _find_line(business)
    ok = bool(line) and await asyncio.to_thread(line.orders.mark_callback_done, callback_id)
    return {"ok": ok} if ok else JSONResponse({"ok": False, "error": "not found or already done"}, 404)


@app.post("/api/tickets/{business}/{ticket_number}/close")
async def ticket_close(business: str, ticket_number: str, request: Request):
    if not _admin_ok(request):
        return _forbidden()
    line = _find_line(business)
    ok = bool(line) and await asyncio.to_thread(line.orders.close_ticket, ticket_number)
    return {"ok": ok} if ok else JSONResponse({"ok": False, "error": "not found or already closed"}, 404)


@app.get("/recordings/{name}")
async def recording(name: str, request: Request):
    import re
    if not _admin_ok(request):
        return _forbidden()
    path = ROOT / "recordings" / name
    # only our own file names - never a path like ../../.env
    if not re.fullmatch(r"call_\d{8}_\d{6}\.wav", name) or not path.exists():
        return JSONResponse({"error": "no such recording"}, 404)
    return FileResponse(path, media_type="audio/wav")


def over_spend_limit() -> bool:
    return SPEND_LIMIT_RUPEES > 0 and _spent_rupees >= SPEND_LIMIT_RUPEES


async def end_at_time_limit(worker: PipelineWorker, pcm: bytes, seconds: float) -> None:
    """Phase 6: after `seconds`, say the time-limit goodbye (cached audio, no voice cost)
    and end the call. Queued at the top of the pipeline, it goes out after whatever
    Sneha is saying right now, and the EndWorkerFrame behind it ends the call once the
    audio has played - the same way the silence goodbye works (silence.py)."""
    await asyncio.sleep(seconds)
    print(f"⏰ call reached its {seconds / 60:.1f}-minute limit - saying goodbye", flush=True)
    await worker.queue_frames([
        OutputAudioRawFrame(audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1),
        EndWorkerFrame(reason="call time limit")])


async def run_call(transport, line: Line, language: str, meter: CreditMeter,
                   agent_task: asyncio.Task, label: str, t_open: float,
                   greet_when_connected: bool = False, caller_number: str | None = None) -> None:
    """One call, whatever the line: plug the transport into the (pre-built) agent, play
    the greeting, run until someone hangs up. Used by phone calls AND browser calls."""
    global _active_calls, _spent_rupees
    agent = await agent_task              # usually finished already (spare agent)
    # Phase 6: the caller ID, so "call me back on this number" works (phone calls only)
    phone, _ = normalize_phone(caller_number) if caller_number else (None, None)
    if phone:
        agent.call_state["caller_number"] = phone
    pipeline = Pipeline([transport.input(), *agent.before_audio_out,
                         transport.output(), *agent.after_audio_out])
    monitor = TurnMonitor()
    end_reason = EndReason()               # Phase 7: why the call ended, for the call log
    worker = PipelineWorker(pipeline, observers=[monitor, end_reason], params=PipelineParams(
        enable_metrics=True, audio_in_sample_rate=PIPELINE_IN_RATE,
        audio_out_sample_rate=SAMPLE_RATE))
    # 👋 the saved greeting goes straight out - she speaks first, at no voice cost
    greeting = OutputAudioRawFrame(audio=line.greetings[language][1], sample_rate=SAMPLE_RATE,
                                   num_channels=1)

    @transport.event_handler("on_client_disconnected")
    async def on_hangup(*_):
        if end_reason.reason is None:
            end_reason.reason = "caller hung up"
            print("📴 caller hung up", flush=True)
        await worker.cancel()

    if greet_when_connected:              # WebRTC: audio flows only once the peer connects
        @transport.event_handler("on_client_connected")
        async def on_connected(*_):
            await worker.queue_frames([greeting])

    _active_calls += 1
    print(f"📞 {label} connected ({line.business.name}, {language}) - {_active_calls} active "
          f"- agent ready {time.perf_counter() - t_open:.2f} s after the line opened", flush=True)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    if not greet_when_connected:
        await worker.queue_frames([greeting])
    time_limit = asyncio.create_task(end_at_time_limit(worker, line.time_up[language],
                                                       CALL_MAX_SECONDS))
    started_at, t_start = time.strftime("%Y-%m-%dT%H:%M:%S"), time.time()
    try:
        await runner.run()
    finally:
        time_limit.cancel()
        _active_calls -= 1
        _spent_rupees += meter.cost(meter.call_chars)
        print("\n" + monitor.summary(), flush=True)
        print(meter.save_and_report(), flush=True)
        if SPEND_LIMIT_RUPEES > 0:
            print(f"💰 this server run: ₹{_spent_rupees:.2f} of its ₹{SPEND_LIMIT_RUPEES:.0f} "
                  f"limit{' - new calls are now refused' if over_spend_limit() else ''}",
                  flush=True)
        # 🗂 Phase 7: one row in logs/calls.db for the dashboard
        try:
            messages = agent.context.get_messages() if agent.context else []
            call_id = await asyncio.to_thread(log_call, CallRecord(
                started_at=started_at, duration_s=time.time() - t_start,
                channel="browser" if label.lower().startswith("browser") else "exotel",
                business=line.business.id, language=language, caller=phone,
                waits=monitor.waits, llm_waits=monitor.llm_waits, detections=monitor.detections,
                messages=messages, transcript=transcript_entries(messages),
                ended_by=end_reason.reason or "ended", voice_chars=meter.call_chars,
                voice_cost_rupees=meter.cost(meter.call_chars), recording=agent.recording))
            print(f"🗂  logged as call #{call_id} (ended by: {end_reason.reason or 'ended'})",
                  flush=True)
        except Exception as e:               # logging must never break the server
            logger.error(f"call log failed: {e}")
        if _active_calls == 0:
            refill_spares()                  # nobody on the line: safe to build


# --- browser calls (Phase 5.2): WebRTC, the same agent, no phone network ----------------
# A browser can't open a phone line, but it speaks WebRTC - the standard for voice/
# video calls in browsers (Google Meet uses it). The page (web/call.html) sends an "offer"
# (what audio it can send/receive and how to reach it); aiortc on our side answers; then
# audio flows both ways, encrypted, with the browser's echo cancellation. Pipecat's
# SmallWebRTCTransport turns that audio into the same frames the phone line produces.

@app.get("/")
async def browser_phone():
    return FileResponse(WEB / "call.html")


@app.get("/config")
async def config():
    """What the page shows: which businesses / languages can be called."""
    return {"key_required": bool(DEMO_KEY), "businesses": [
        {"id": line.business.id, "name": line.business.name, "agent": line.business.agent_name,
         "languages": [{"code": c, "name": get_language(c).name} for c in line.business.languages]}
        for line in LINES.values()]}


@app.post("/api/offer")
async def offer(request: SmallWebRTCRequest, background_tasks: BackgroundTasks, http: Request):
    data = request.request_data or {}
    if DEMO_KEY and not hmac.compare_digest(str(data.get("key", "")), DEMO_KEY):
        return JSONResponse({"error": "This demo needs an access key in the link."}, 403)
    if over_spend_limit():
        return JSONResponse({"error": "This demo has used its voice budget for today - "
                                      "please try again tomorrow."}, 503)
    if _active_calls >= MAX_CALLS:
        return JSONResponse({"error": "All lines are busy - please try again in a minute."}, 503)
    if wait := VISITORS.check(visitor_ip(http.headers, http.client.host if http.client else None)):
        print(f"📵 browser call refused: too many calls from one visitor", flush=True)
        return JSONResponse({"error": f"You've made several calls in a short time - please "
                                      f"try again in {wait_text(wait)}."}, 429)
    line = LINES.get(str(data.get("business", ""))) or pick_line("")
    language = pick_language(line, data.get("language"))
    meter, agent = take_agent(line, language)
    t_open = time.perf_counter()
    print(f"🌐 browser call: {line.business.name}, {language}", flush=True)

    async def on_connection(connection):
        transport = SmallWebRTCTransport(webrtc_connection=connection, params=TransportParams(
            audio_in_enabled=True, audio_out_enabled=True))
        background_tasks.add_task(run_call, transport, line, language, meter, agent,
                                  "browser call", t_open, True)

    return await _webrtc.handle_web_request(request=request, webrtc_connection_callback=on_connection)


@app.patch("/api/offer")
async def ice_candidate(request: SmallWebRTCPatchRequest):
    await _webrtc.handle_patch_request(request)
    return {"status": "success"}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    logger.remove()
    logger.add(sys.stderr, level=os.getenv("LOG_LEVEL", "WARNING"))
    load_lines()
    print(f"\n☎  server on http://localhost:{PORT} - browser call page: /   Exotel: /exotel "
          f"- max {MAX_CALLS} calls at once", flush=True)
    print(f"   📊 dashboard: http://localhost:{PORT}/dashboard"
          f"{'?key=' + ADMIN_KEY if ADMIN_KEY else ''}", flush=True)
    print(f"   limits: {CALL_MAX_SECONDS / 60:g} min per call, ₹{SPEND_LIMIT_RUPEES:g} of voice "
          f"per server run (CALL_MAX_MINUTES / SPEND_LIMIT_RUPEES in .env)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    try:
        main()
    except BusinessError as e:
        sys.exit(f"❌ {e}")
