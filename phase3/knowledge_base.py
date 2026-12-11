"""knowledge_base.py - Phase 3, step 3.3: the business's documents in a vector database.

Step 3.2 embedded the documents every time (≈14 s) - too slow for the start of a call.
Chroma SAVES the vectors on disk, so they're embedded once and reused:

    index/chroma/                     <- Chroma's files (on D:, ignored by git)
       collection "saffron_lane"      <- one collection per business, never mixed
          id: "returns_and_refunds#refund-timelines"
          document: "Returns, exchanges and refunds > Refund timelines\nThe refund starts..."
          embedding: [1024 numbers]
          metadata: source file, heading, content hash

Keeping it in sync: every chunk stores a hash (fingerprint) of its text. sync()
re-chunks the documents (fast, no embedding), compares hashes, and embeds ONLY the
sections that are new or edited, and deletes sections that were removed. If the
embedding model changes, all old vectors are useless (different "coordinate system"),
so the collection is rebuilt from scratch.

Searching: embed the caller's question (~50 ms) and ask Chroma for the closest chunks.
"""

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path

from business import Business
from knowledge import Chunk, Embedder, chunk_documents

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = Path(os.getenv("INDEX_DIR", str(ROOT / "index" / "chroma")))
TOP_K = int(os.getenv("RAG_TOP_K", "4"))   # 3.2: right section in the top 4 for 20/20 questions


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Hit:
    id: str
    heading: str
    source: str
    text: str
    score: float        # cosine similarity: higher = closer in meaning


@dataclass
class SyncReport:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    rebuilt: bool = False
    secs: float = 0.0

    def __str__(self):
        what = "rebuilt from scratch" if self.rebuilt else "synced"
        return (f"{what} in {self.secs:.1f}s: {self.added} added, {self.updated} updated, "
                f"{self.removed} removed, {self.unchanged} unchanged")


class KnowledgeBase:
    """One business's documents, searchable by meaning."""

    def __init__(self, business: Business, embedder: Embedder | None = None):
        import chromadb
        from chromadb.config import Settings

        self.business = business
        self.embedder = embedder or Embedder()
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        # anonymized_telemetry=False: Chroma would otherwise send usage stats out.
        self._client = chromadb.PersistentClient(
            path=str(INDEX_DIR), settings=Settings(anonymized_telemetry=False))
        self._collection = self._open_collection()

    def _open_collection(self, fresh: bool = False):
        name = self.business.id
        if fresh:
            self._client.delete_collection(name)
        # embedding_function=None: WE give Chroma the vectors (our e5 model). Without
        # this, Chroma would download its own English-only model to C:.
        return self._client.get_or_create_collection(
            name=name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine", "embed_model": self.embedder.model_name},
        )

    # --- keeping the index up to date ----------------------------------------------

    def sync(self) -> SyncReport:
        t = time.perf_counter()
        report = SyncReport()
        if (self._collection.metadata or {}).get("embed_model") != self.embedder.model_name:
            self._collection = self._open_collection(fresh=True)   # model changed
            report.rebuilt = True

        chunks = chunk_documents(self.business.knowledge_files())
        stored = self._collection.get(include=["metadatas"])
        stored_hash = {i: (m or {}).get("hash") for i, m in zip(stored["ids"], stored["metadatas"])}

        changed: list[Chunk] = []
        for c in chunks:
            old = stored_hash.get(c.id)
            if old == _hash(c.text):
                report.unchanged += 1
            else:
                changed.append(c)
                if old is None:
                    report.added += 1
                else:
                    report.updated += 1

        if changed:
            vecs = self.embedder.embed_passages([c.text for c in changed])
            self._collection.upsert(
                ids=[c.id for c in changed],
                documents=[c.text for c in changed],
                embeddings=vecs.tolist(),
                metadatas=[{"source": c.source, "heading": c.heading, "hash": _hash(c.text)}
                           for c in changed],
            )

        gone = sorted(set(stored_hash) - {c.id for c in chunks})
        if gone:
            self._collection.delete(ids=gone)
            report.removed = len(gone)

        report.secs = time.perf_counter() - t
        return report

    def count(self) -> int:
        return self._collection.count()

    # --- searching ---------------------------------------------------------------------

    def search(self, question: str, k: int = TOP_K) -> list[Hit]:
        """The k chunks closest in meaning to the question, best first."""
        return self.search_many([question], k)[0]

    def search_many(self, questions: list[str], k: int = TOP_K) -> list[list[Hit]]:
        """Several searches at once: the questions are embedded in ONE model call
        (the expensive part), then Chroma answers all of them in one query."""
        qvs = self.embedder.embed_queries(questions)
        res = self._collection.query(
            query_embeddings=qvs.tolist(), n_results=min(k, max(self.count(), 1)),
            include=["documents", "metadatas", "distances"])
        return [
            [Hit(id=i, heading=(m or {}).get("heading", ""), source=(m or {}).get("source", ""),
                 text=d, score=1.0 - dist)     # Chroma returns cosine DISTANCE = 1 - similarity
             for i, d, m, dist in zip(ids, docs, metas, dists)]
            for ids, docs, metas, dists in zip(res["ids"], res["documents"],
                                               res["metadatas"], res["distances"])
        ]
