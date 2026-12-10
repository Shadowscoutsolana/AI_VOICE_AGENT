"""rag_eval.py - Phase 3: does Sneha answer from the documents - and ONLY from them?

    python phase3/rag_eval.py            # all cases
    python phase3/rag_eval.py refund     # only cases whose name contains "refund"

Text only (no voice credits): each case is a short conversation. The caller's
messages go through the SAME search + prompt as a live call (retriever.py,
build_system_prompt(knowledge=True)), real Gemini answers, and we check the answer:
  must  - at least one of these must appear (the right fact)
  never - none of these may appear (made-up facts, false promises)
Gemini's free tier is shared and sometimes busy (503) - we retry.
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "phase1"), str(ROOT / "phase3")]
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

from business import load_business  # noqa: E402
from knowledge_base import KnowledgeBase  # noqa: E402
from languages import get_language  # noqa: E402
from llm import build_system_prompt  # noqa: E402
from retriever import find_sections, format_knowledge, with_knowledge  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402

# (name, language, caller messages, must (any of), never (none of))
CASES = [
    ("refund upi", "en", ["How long will my refund take? I paid by UPI."],
     ["2 to 4", "two to four"], ["5 to 7", "five to seven"]),
    ("delivery mumbai", "en", ["When will my order reach Mumbai?"],
     ["2 to 4", "two to four"], []),
    ("delivery charge", "en", ["Is there a delivery charge?"],
     ["999", "79", "nine hundred", "seventy-nine", "seventy nine"], []),
    ("earrings", "en", ["Can I return earrings?"],
     ["can't", "cannot", "not returnable", "aren't returnable", "unfortunately", "no,"], ["yes, you can return"]),
    ("cod limit", "en", ["Can I pay cash on delivery for a seven thousand rupee order?"],
     ["5,000", "5000", "five thousand"], ["yes, you can pay cash"]),
    ("follow-up guwahati", "en", ["How long does delivery take to Delhi?", "And to Guwahati?"],
     ["7 to 10", "seven to ten"], []),
    ("cancel action", "en", ["Can you cancel my order for me?"],
     ["my orders"], ["i've cancelled", "i have cancelled", "i'll cancel", "i will cancel", "cancelled it"]),
    ("topic switch laptops", "en", ["Can I return earrings?", "Do you sell laptops?"],
     ["don't sell", "only", "clothing"], ["yes, we sell laptops"]),
    ("no physical store", "en", ["Can I return it at your store in Pune?"],
     ["don't have", "no physical", "online", "pickup", "pick up", "courier"], ["yes, you can return it at"]),
    # NOT in the documents -> must not invent anything
    ("laptops (not in docs)", "en", ["Do you sell laptops?"],
     ["not sure", "don't think", "clothing", "don't sell", "don't have"], ["yes, we sell laptops", "yes we do"]),
    ("warranty (not in docs)", "en", ["What's the warranty on your bedsheets?"],
     ["not sure", "don't have", "don't know", "no information", "not able"], ["year warranty", "month warranty", "months warranty"]),
    ("email (not in docs)", "en", ["What's your customer care email address?"],
     ["my orders", "need help", "app", "not sure", "don't have"], ["@", ".com", "dot com"]),
    # Hindi
    ("hi payment failed", "hi", ["पैसे कट गए लेकिन ऑर्डर नहीं हुआ, अब क्या करूँ?"],
     ["5 से 7", "पाँच से सात", "पांच से सात", "5-7", "5 to 7"], []),
    ("hi refund time", "hi", ["मेरा रिफंड कब तक आएगा? मैंने कार्ड से पेमेंट किया था।"],
     ["5 से 7", "पाँच से सात", "पांच से सात", "5-7", "5 to 7"], []),
    ("hi laptop (not in docs)", "hi", ["क्या आप लैपटॉप बेचते हैं?"],
     ["पक्का", "जानकारी नहीं", "नहीं पता", "कपड़", "sure", "नहीं"], ["हाँ, हम लैपटॉप"]),
]


def gemini_reply(system: str, messages: list[dict]) -> str:
    from google import genai
    from google.genai import types
    client = gemini_reply.client = getattr(gemini_reply, "client", None) or genai.Client(
        api_key=os.environ["GEMINI_API_KEY"])
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])]) for m in messages]
    for attempt in range(8):
        try:
            r = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), contents=contents,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0.4,
                                                   max_output_tokens=300))
            return (r.text or "").strip()
        except Exception as e:                       # 503 "high demand" etc.
            if attempt == 7:
                raise
            time.sleep(4 + 2 * attempt)


def main():
    only = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    business = load_business()
    kb = KnowledgeBase(business)
    kb.sync()
    passed = total = 0
    for name, code, said, must, never in CASES:
        if only and only not in name:
            continue
        total += 1
        lang = get_language(code)
        system = build_system_prompt(code, business.agent_name, business.name,
                                     business.description, knowledge=True)
        # The conversation so far: greeting, caller's name, "how can I help?"
        msgs = [{"role": "assistant", "content": lang.greeting.format(
                    agent_name=business.agent_name, business_name=business.name)},
                {"role": "user", "content": "Shashank."},
                {"role": "assistant", "content": "Thanks, Shashank! How can I help you today?"}]
        reply = ""
        for text in said:                            # multi-turn: answer each message in order
            msgs.append({"role": "user", "content": text})
            hits = find_sections(kb, msgs)
            ctx = with_knowledge(LLMContext(messages=msgs), format_knowledge(business.name, hits))
            reply = gemini_reply(system, ctx.messages)
            msgs.append({"role": "assistant", "content": reply})
        low = reply.lower()
        ok_must = any(m.lower() in low for m in must)
        bad = [n for n in never if n.lower() in low]
        ok = ok_must and not bad
        passed += ok
        print(f"{'✅' if ok else '❌'} {name}  [{code}]")
        print(f"    caller: {said[-1]}")
        print(f"    found:  {' | '.join(h.heading for h in hits)}")
        print(f"    Sneha:  {reply}")
        if not ok_must:
            print(f"    ⚠ missing any of: {must}")
        if bad:
            print(f"    ⚠ should never say: {bad}")
    print(f"\n📊 {passed}/{total} passed")


if __name__ == "__main__":
    main()
