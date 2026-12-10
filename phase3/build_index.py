"""build_index.py - Phase 3, step 3.3: (re)build a business's knowledge index.

    python phase3/build_index.py                 # the default business
    python phase3/build_index.py saffron_lane
    python phase3/build_index.py --test          # + search check with 20 questions

Run it after editing the documents in businesses/<id>/knowledge/. Only new or
changed sections are embedded again. (The agent also syncs at the start of every
call, so forgetting this is safe - it just makes that call start a bit slower.)
Free: everything runs locally.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "phase1"), str(ROOT / "phase3")]
sys.stdout.reconfigure(encoding="utf-8")

from business import load_business  # noqa: E402
from knowledge_base import INDEX_DIR, TOP_K, KnowledgeBase  # noqa: E402


def search_check(kb: KnowledgeBase) -> None:
    """The same 20 questions as step 3.2, now answered by Chroma."""
    from embed_test import IN_DOCS, NOT_IN_DOCS
    kb.search("warm-up")
    found, times = 0, []
    for q, want in IN_DOCS:
        t = time.perf_counter()
        hits = kb.search(q)
        times.append((time.perf_counter() - t) * 1000)
        ok = any(h.id.split("#")[1] in want for h in hits)
        found += ok
        print(f"  {'✅' if ok else '❌'} {q}  ->  {hits[0].heading} ({hits[0].score:.2f})")
    print(f"\n📊 right section among the {TOP_K} given to the LLM: {found}/{len(IN_DOCS)}")
    for q in NOT_IN_DOCS[:3]:
        print(f"   not in docs: \"{q}\" -> closest {kb.search(q)[0].heading}")
    print(f"⏱  search: avg {sum(times) / len(times):.0f} ms, worst {max(times):.0f} ms")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("business", nargs="?", default=None)
    p.add_argument("--test", action="store_true", help="also run the 20-question search check")
    args = p.parse_args()

    business = load_business(args.business)
    print(f"🏢 {business.name}: {len(business.knowledge_files())} documents -> {INDEX_DIR}")
    t = time.perf_counter()
    kb = KnowledgeBase(business)
    print(f"   model {kb.embedder.model_name} + Chroma opened in {time.perf_counter() - t:.1f}s")
    print(f"   {kb.sync()} -> {kb.count()} sections in the index\n")
    if args.test:
        search_check(kb)


if __name__ == "__main__":
    main()
