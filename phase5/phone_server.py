"""phone_server.py - Phase 5: Sneha answers calls from the browser.

  🌐 browser  GET /  -> web/call.html -> POST /api/offer (WebRTC, free)

Per call, the SAME Pipecat agent as on the laptop runs (phase2/streaming_agent.py
build_agent). Only the two ends change:
    laptop:   LocalAudioTransport (mic + speaker)
    browser:  SmallWebRTCTransport

Loaded ONCE at startup and shared by every call (the 4.3 lesson: loading the knowledge
base mid-call froze the audio): each business's knowledge base, order store and the
saved greeting audio.

Protection (this server is on the public internet, and every call costs credits):
  - the call link carries a secret key (DEMO_KEY)
  - At most MAX_CALLS calls at once (free tiers!); more get a polite "busy" message.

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
for folder in ("phase1", "phase2", "phase3", "phase4"):
    sys.path.insert(0, str(ROOT / folder))

import uvicorn  # noqa: E402
from fastapi import BackgroundTasks, FastAPI  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from loguru import logger  # noqa: E402

from streaming_agent import build_agent, load_knowledge_base  # noqa: E402  (loads .env)
from business import BusinessError, available_businesses, load_business  # noqa: E402
from languages import get_language  # noqa: E402
from orders import open_order_store  # noqa: E402
from turn_monitor import TurnMonitor  # noqa: E402
from voice import SAMPLE_RATE, CreditMeter, greeting_audio  # noqa: E402

from pipecat.frames.frames import OutputAudioRawFrame  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import WorkerRunner  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.transports.base_transport import TransportParams  # noqa: E402
from pipecat.transports.smallwebrtc.connection import IceServer  # noqa: E402
from pipecat.transports.smallwebrtc.request_handler import (  # noqa: E402
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport  # noqa: E402

PORT = int(os.getenv("PHONE_PORT", "8765"))
MAX_CALLS = int(os.getenv("MAX_CALLS", "2"))
# Phase 5.2 browser calls: if set, the page must carry ?key=<DEMO_KEY> - so a stranger who
# finds the public tunnel address can't spend our API credits.
DEMO_KEY = os.getenv("DEMO_KEY", "").strip()
WEB = Path(__file__).resolve().parent / "web"
# STUN: lets the browser and this server find a network path to each other (free, Google)
_webrtc = SmallWebRTCRequestHandler(ice_servers=[IceServer(urls="stun:stun.l.google.com:19302")])
# The caller's audio is converted to 16 kHz for us: Silero VAD and smart-turn are
# built for 16 kHz. Our audio leaves at the voice's 24 kHz.
PIPELINE_IN_RATE = 16000


@dataclass
class Line:
    """Everything one business needs to take calls - built once at startup."""
    business: object
    kb: object
    orders: object
    greetings: dict            # language code -> (text, pcm audio)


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
        greetings = {}
        for code in business.languages:
            lang = get_language(code)
            text = lang.greeting.format(agent_name=business.agent_name, business_name=business.name)
            pcm, made_now = greeting_audio(text, lang)
            greetings[code] = (text, pcm)
            if made_now:
                print(f"   (greeting [{code}] recorded once: {len(text)} chars)", flush=True)
        LINES[business.id] = Line(business, kb, orders, greetings)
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
    in) - here as ?language=hi in the call link. Default: the business's first language."""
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


async def run_call(transport, line: Line, language: str, meter: CreditMeter,
                   agent_task: asyncio.Task, label: str, t_open: float,
                   greet_when_connected: bool = False) -> None:
    """One call, whatever the line: plug the transport into the (pre-built) agent, play
    the greeting, run until someone hangs up. Used by phone calls AND browser calls."""
    global _active_calls
    agent = await agent_task              # usually finished already (spare agent)
    pipeline = Pipeline([transport.input(), *agent.before_audio_out,
                         transport.output(), *agent.after_audio_out])
    monitor = TurnMonitor()
    worker = PipelineWorker(pipeline, observers=[monitor], params=PipelineParams(
        enable_metrics=True, audio_in_sample_rate=PIPELINE_IN_RATE,
        audio_out_sample_rate=SAMPLE_RATE))
    # 👋 the saved greeting goes straight out - she speaks first, at no voice cost
    greeting = OutputAudioRawFrame(audio=line.greetings[language][1], sample_rate=SAMPLE_RATE,
                                   num_channels=1)

    @transport.event_handler("on_client_disconnected")
    async def on_hangup(*_):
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
    try:
        await runner.run()
    finally:
        _active_calls -= 1
        print("\n" + monitor.summary(), flush=True)
        print(meter.save_and_report(), flush=True)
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
async def offer(request: SmallWebRTCRequest, background_tasks: BackgroundTasks):
    data = request.request_data or {}
    if DEMO_KEY and not hmac.compare_digest(str(data.get("key", "")), DEMO_KEY):
        return JSONResponse({"error": "This demo needs an access key in the link."}, 403)
    if _active_calls >= MAX_CALLS:
        return JSONResponse({"error": "All lines are busy - please try again in a minute."}, 503)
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
    print(f"\n☎  server on http://localhost:{PORT} - browser call page: / "
          f"- max {MAX_CALLS} calls at once", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    try:
        main()
    except BusinessError as e:
        sys.exit(f"❌ {e}")
