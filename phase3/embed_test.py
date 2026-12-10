"""embed_test.py - Phase 3, step 3.2: does meaning-search find the right section?

    python phase3/embed_test.py [model name]

For each question we know which section(s) SHOULD come back. We print the top 3
matches with their cosine similarity, count hits, and time each search.
The "not in the documents" questions show how LOW a score is for an unrelated
question - that's what we'll use to decide when Sneha should say "I'm not sure".
Free: runs locally, no API calls.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "phase1"), str(ROOT / "phase3")]
sys.stdout.reconfigure(encoding="utf-8")

from business import load_business  # noqa: E402
from knowledge import Embedder, chunk_documents  # noqa: E402

# question -> the section(s) that correctly answer it
IN_DOCS = [
    ("Can I send it back?", {"return-window", "how-to-start-a-return"}),
    ("How long will my refund take?", {"refund-timelines"}),
    ("When will my order arrive in Mumbai?", {"delivery-times"}),
    ("Is delivery free?", {"delivery-charges"}),
    ("Can I pay cash when it arrives?", {"cash-on-delivery"}),
    ("Money got deducted but the order failed", {"payment-failed-but-money-was-deducted"}),
    ("I got the wrong size, can I swap it?", {"exchanges"}),
    ("The kurta came torn", {"damaged-defective-or-wrong-items"}),
    ("What time are you open?", {"support-hours"}),
    ("Can I use two coupons together?", {"coupons"}),
    ("What size is a king bedsheet?", {"home-decor-sizes"}),
    ("How do I cancel my order?", {"cancelling-an-order"}),
    ("Tracking says delivered but I didn't get it", {"late-or-missing-orders"}),
    # Hindi (Devanagari)
    ("पैसे कब वापस आएंगे?", {"refund-timelines"}),
    ("मेरा ऑर्डर कब तक आएगा?", {"delivery-times"}),
    ("क्या मैं कैश में पेमेंट कर सकता हूँ?", {"cash-on-delivery", "payment-methods"}),
    ("क्या मैं ईयररिंग्स वापस कर सकती हूँ?", {"items-that-cannot-be-returned"}),
    ("पैसे कट गए पर ऑर्डर नहीं हुआ", {"payment-failed-but-money-was-deducted"}),
    # Hinglish (Hindi in English letters - Deepgram sometimes writes it this way)
    ("mera order kab aayega", {"delivery-times"}),
    ("refund kab milega", {"refund-timelines"}),
]
NOT_IN_DOCS = [
    "What's the weather today?",
    "Do you sell laptops?",
    "Who won the cricket match yesterday?",
    "Can you book a flight for me?",
    "Hello?",
    "My name is Shashank.",
    "आज मौसम कैसा है?",
]


def main():
    business = load_business()
    chunks = chunk_documents(business.knowledge_files())
    print(f"🏢 {business.name}: {len(chunks)} chunks\n")

    print("⏬ loading the embedding model (first run downloads ~0.22 GB to models/)...")
    emb = Embedder(sys.argv[1]) if len(sys.argv) > 1 else Embedder()
    print(f"   {emb.model_name} loaded in {emb.load_secs:.1f}s")

    t = time.perf_counter()
    vecs = emb.embed_passages([c.text for c in chunks])
    print(f"   embedded all {len(chunks)} chunks in {time.perf_counter() - t:.2f}s "
          f"-> {vecs.shape[0]} vectors x {vecs.shape[1]} numbers\n")

    def search(q):
        t = time.perf_counter()
        qv = emb.embed_query(q)
        scores = vecs @ qv                      # cosine similarity with every chunk
        top = scores.argsort()[::-1][:3]
        return [(chunks[i], float(scores[i])) for i in top], (time.perf_counter() - t) * 1000

    emb.embed_query("warm-up")                    # the first call is always slower
    hit1 = hit3 = 0
    times, best_in = [], []
    print("✅ = right section first, 🟡 = in top 3, ❌ = missed\n")
    for q, want in IN_DOCS:
        res, ms = search(q)
        times.append(ms)
        ids = [c.id.split("#")[1] for c, _ in res]
        first, in3 = ids[0] in want, any(i in want for i in ids)
        hit1 += first
        hit3 += in3
        best_in.append(res[0][1])
        mark = "✅" if first else ("🟡" if in3 else "❌")
        print(f"{mark} {q}")
        for (c, s), i in zip(res, ids):
            print(f"      {s:.2f}  {c.heading}{'  ◀' if i in want else ''}")

    print("\n🚫 NOT in the documents (best score should be LOW):")
    best_out = []
    for q in NOT_IN_DOCS:
        res, ms = search(q)
        times.append(ms)
        best_out.append(res[0][1])
        print(f"   {res[0][1]:.2f}  {q}   (closest: {res[0][0].heading})")

    n = len(IN_DOCS)
    print(f"\n📊 right section FIRST: {hit1}/{n} | in TOP 3: {hit3}/{n}")
    print(f"   best score - questions in docs: {min(best_in):.2f} to {max(best_in):.2f} "
          f"| not in docs: {min(best_out):.2f} to {max(best_out):.2f}")
    print(f"⏱  one search (embed the question + compare with all chunks): "
          f"avg {sum(times) / len(times):.0f} ms, worst {max(times):.0f} ms")


if __name__ == "__main__":
    main()
