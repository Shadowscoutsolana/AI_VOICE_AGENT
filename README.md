# Sneha - a real-time AI voice agent for customer support

Sneha answers support calls for **Saffron Lane**, an invented online store in India. She speaks
**English and Hindi/Hinglish**, answers from the store's own documents, looks up and cancels orders,
opens support tickets, and books a callback from a human when the caller asks for one.

Callers reach her in two ways:

- **from a browser**: a link that opens a call page (WebRTC, free)
- **from a real Indian phone number**: Exotel streams the call to the server

Every finished call lands in an **admin dashboard** with the transcript, the recording, timings and
what she did on the call.

> Saffron Lane, its products, customers and orders are made up. The demo order database is generated
> by `phase4/seed_orders.py`.

---

## What it does

| | |
|---|---|
| **Real-time conversation** | Streaming speech-to-text → LLM → text-to-speech. She starts speaking about 2 s after the caller stops (measured average on real calls: 2.1 s on Exotel, 2.8 s in the browser). |
| **Turn taking** | Silero VAD + Pipecat's smart-turn model. She waits longer while the caller reads out a number ("order 4128… 3095"), and ends the turn quickly on a clear sentence end. Callers can interrupt her, but "okay" or "hmm" on its own doesn't stop her. |
| **Knowledge base (RAG)** | The store's Markdown documents are embedded locally (multilingual-e5-large, no PyTorch) into Chroma. On every caller turn the best sections go to the LLM. |
| **Tools** | `check_order_status`, `cancel_order`, `create_support_ticket`, `request_callback`, using Gemini function calling against a SQLite order database. |
| **Safety in code, not only in the prompt** | Cancelling requires the last 4 digits of the phone number on the order, checked in SQL, with 3 wrong tries per call. A cancel is blocked unless the caller confirmed it. A callback number must be one the caller actually said, or the caller ID. The caller's name is only used in the thank-you and the goodbye. |
| **Human handoff** | "I want to talk to a person" books a callback, which appears in the dashboard's support queue. |
| **Reliability** | *Hedged requests*: a stuck LLM request gets a parallel twin after 1.5 s and 3 s. *Backup routes*: on a quota or key error she switches to backup models or a backup key. If nothing answers, she says a short apology and hangs up instead of leaving silence. |
| **Call limits** | 6 minutes per call (polite goodbye), 2 calls at once, a voice-credit limit per server run, 5 calls per visitor per hour. |
| **Silence handling** | "Are you still there?" twice, then a polite goodbye and hang-up. |
| **Dashboard** | Calls, response times, outcomes, how calls ended, cost, transcripts and recordings, the callback/ticket queue with *Mark done* / *Close*, and test-score history. Protected by its own admin key. |

## How a call flows

```mermaid
flowchart LR
    caller(["📞 Caller<br/>browser or phone"]) -->|audio| tin["Transport<br/>WebRTC / Exotel WebSocket"]
    tin --> stt["Deepgram<br/>speech → text"]
    stt --> turn["Turn detection<br/>Silero VAD + smart-turn<br/>+ number patience"]
    turn --> rag["Knowledge retriever<br/>Chroma + e5 embeddings"]
    rag --> llm["Gemini<br/>hedged + backup routes"]
    llm <-->|function calls| tools[("Order tools<br/>SQLite")]
    llm --> tts["Sarvam TTS<br/>name guard, pronunciations"]
    tts --> tout["Transport"] -->|audio| caller
    tout -.-> log[("Call log<br/>SQLite")] -.-> dash["Admin dashboard"]
    tools -.-> dash
```

One **engine** serves any number of businesses. A business is just a folder
(`businesses/<id>/profile.yaml` + `knowledge/*.md`), and the dialed number decides which one answers.

## Tech stack

| Part | Choice |
|---|---|
| Pipeline | [Pipecat](https://github.com/pipecat-ai/pipecat) 1.18 (Python 3.12) |
| Speech → text | Deepgram nova-3 (streaming) |
| LLM | Google Gemini `gemini-3.5-flash-lite` (backups: `gemini-3.1-flash-lite`, `gemini-2.5-flash-lite`) |
| Text → speech | Sarvam AI bulbul:v3, voice "ritu" (Cartesia also supported) |
| Knowledge base | fastembed (`intfloat/multilingual-e5-large`, ONNX) + Chroma |
| Server | FastAPI + uvicorn; WebRTC via aiortc; Exotel via Pipecat's Exotel serializer |
| Public address | Cloudflare quick tunnel (no account needed) |
| Data | SQLite: orders, tickets, callbacks, call log |

---

## Setup

Tested on **Windows 11** with **Python 3.12**. `run_phone.py` uses `tools/cloudflared.exe`; on
macOS or Linux, install `cloudflared` and change the path in `phase5/run_phone.py`.

```bash
# 1. virtual environment + packages
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install --no-cache-dir -r requirements.txt

# 2. keys: copy the example and fill in the 3 required keys (Gemini, Deepgram, Sarvam)
copy .env.example .env
python scripts/check_keys.py          # checks each key with a free request; never prints them

# 3. demo order database (12 made-up orders, dates relative to today)
python phase4/seed_orders.py

# 4. the public tunnel: download cloudflared-windows-amd64.exe from
#    https://github.com/cloudflare/cloudflared/releases  ->  save it as tools/cloudflared.exe
```

The first start downloads the embedding model (~2.2 GB into `models/`) and builds the knowledge
index (`index/`). Later starts take a few seconds. Both folders are git-ignored.

## Run

```bash
python phase5/run_phone.py
```

It starts the server and the tunnel, then prints three links:

- **📞 call link**: open it in any browser (a phone browser works too) and press *Call*. It carries a
  random `?key=` that changes every run, so only people you give it to can call.
- **📊 dashboard**: for you only, protected by a separate admin key.
- **☎ Exotel address**: for phone calls (see below).

Other ways to talk to her:

```bash
python phase2/streaming_agent.py                 # on the laptop: microphone + speakers
python phase2/streaming_agent.py --language hi   # in Hindi
python phase4/tool_chat.py                       # type instead of speaking (no voice cost)
```

### Phone calls with Exotel (optional)

1. In Exotel's **App Bazaar**, create a call flow: **Voicebot** step → **Hangup** step.
2. Fill in the `EXOTEL_*` values and `MY_PHONE_NUMBER` in `.env`.
3. Run `python phase5/run_phone.py --exotel-call-me`, paste the printed `wss://…/exotel?key=…`
   address into the Voicebot step, save, then press Enter. Exotel calls your mobile.

The tunnel address is new every run, so step 3's paste is needed each time.

---

## Adding a business

```
businesses/<id>/
├── profile.yaml        # name, agent name, languages, pronunciations, phone numbers
└── knowledge/*.md      # anything callers ask about: policies, delivery, products...
```

The index updates itself on the next start (`python phase3/build_index.py <id> --test` also checks
search quality). Order tools need an order database (`python phase4/seed_orders.py --business <id>`
shows the format). Without one, the agent runs in talk-only mode.

## Tests

**Offline: free, no API calls**

```bash
python phase2/turn_end_test.py       # end-of-turn decisions, number patience
python phase2/name_guard_test.py     # caller's name only in thank-you and goodbye
python phase4/orders_test.py         # order database functions
python phase4/safety_test.py         # cancel guard, injection and privacy checks
python phase6/handoff_test.py        # phone-digit check, callbacks, call limits
python phase7/call_log_test.py       # call log + dashboard numbers
python phase8/limits_test.py         # per-visitor limit
python phase8/llm_fallback_test.py   # backup LLM routes + the apology
```

**With the real LLM: free Gemini quota, no voice cost**

```bash
python phase3/rag_eval.py            # 37 questions: answers only from the documents
python phase4/tool_eval.py           # 34 conversations: tools, Hindi, safety, handoff
python phase4/pipeline_tool_test.py  # tool calls inside the real Pipecat pipeline
```

Full `tool_eval.py` runs are saved to `evals/history.jsonl` and plotted on the dashboard.

**Without a phone:** `phase5/fake_exotel_call.py` and `phase5/fake_browser_call.py` play the caller's
side against a running server.

## Costs and limits

All services have free tiers or trial credit. The only per-use cost is the voice, at Sarvam's
roughly ₹30 per 10,000 characters spoken (about ₹1–4 per call). Saved phrases (greeting,
time-limit goodbye) are recorded once and reused for free. Every call prints its voice cost, and the
server refuses new calls after `SPEND_LIMIT_RUPEES` (default ₹15) per run. All limits are in
`.env.example`.

## Project layout

The project was built in phases, and each folder is one step. Every file starts with a docstring
explaining what it does and why.

| Folder | What's in it |
|---|---|
| `phase1/` | First voice loop (record → transcribe → answer → speak), prompts, language settings |
| `phase2/` | The real-time Pipecat agent: streaming, turn detection, interruptions, silence, hedged LLM, voice + credit meter, call recorder |
| `phase3/` | Business profiles, document chunking + embeddings, Chroma knowledge base, retriever, RAG eval |
| `phase4/` | Order database, tool definitions + guards, tools in the pipeline, tool eval |
| `phase5/` | Phone server (browser + Exotel), `run_phone.py`, call page, dashboard page, fake-call testers |
| `phase6/` | Tests for identity checks, human handoff and call limits |
| `phase7/` | Call log (SQLite) behind the dashboard |
| `phase8/` | Per-visitor limit, LLM fallback tests |
| `businesses/` | One folder per business (Saffron Lane) |
| `evals/` | Test-score history |
| `scripts/` | `check_keys.py` |

Helpers used while building it: `phase2/voice_samples.py`, `voice_speed_samples.py`,
`pronounce_samples.py` (pick the voice, speed and spellings by ear), `llm_stall_test.py` (measures
LLM stalls), `review_call.py` (turns a recorded call into a timeline) and `phase3/embed_test.py`.

## Privacy

- Keys live only in `.env` (git-ignored).
- The call log, recordings and order databases are git-ignored.
- The dashboard stores and shows only the **last 4 digits** of a caller's number.
- The dashboard needs `ADMIN_KEY`, which is separate from the call link's key.
