"""knowledge.py - Phase 3, step 3.2: split documents into chunks and embed them.

1. CHUNKING - a document is cut into pieces, one per "## " section:
       orders_and_delivery.md  ->  "Delivery times", "Delivery charges", "Tracking an order"...
   Why sections? A chunk must be about ONE thing (so a search can find it) and make
   sense on its own (so the LLM can answer from it). Our documents are written that
   way, so their headings are natural cut points. Each chunk keeps its document title
   and heading - "Returns, exchanges and refunds > Refund timelines" - because the
   heading often carries the meaning ("timelines") that the body doesn't repeat.

2. EMBEDDING - each chunk becomes a vector of 1024 numbers that captures its MEANING.
   Similar meaning -> vectors pointing the same way, measured by cosine similarity.
   "Can I send it back?" lands near the Returns chunk even with no words in common -
   and so does the Hindi "क्या मैं इसे वापस भेज सकता हूँ?".

   Model: intfloat/multilingual-e5-large (2.2 GB, ~100 languages), run locally by
   fastembed on onnxruntime - no PyTorch, no API key, no network per search.
   Chosen by MEASURING (phase3/embed_test.py, 20 English/Hindi/Hinglish questions):
       model (size)        right section in top 1 / top 4   time per search
       MiniLM  (0.22 GB)        10 / 17                       ~16 ms
       mpnet   (1.0 GB)         16 / 19                       ~47 ms
       e5-large (2.2 GB)        18 / 20                       ~50 ms
   Catch: e5 scores everything high (unrelated questions ~0.75, real ones 0.76-0.90),
   so a score can't decide "is this in the documents?" - the LLM decides that from
   the chunks it's given (step 3.4).
"""

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Models are big - keep them on D: (C: is nearly full) and out of git.
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(ROOT / "models")))
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-large")


@dataclass(frozen=True)
class Chunk:
    id: str          # "returns_and_refunds#refund-timelines" - stable, so re-indexing updates it
    source: str      # file name, e.g. "returns_and_refunds.md"
    title: str       # document title (the "# " line)
    heading: str     # section heading (the "## " line)
    body: str        # the section text

    @property
    def text(self) -> str:
        """What gets embedded AND what the LLM reads: title > heading, then the body."""
        return f"{self.title} > {self.heading}\n{self.body}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_document(path: Path) -> list[Chunk]:
    """Split one markdown file into one chunk per '## ' section."""
    title, heading, lines, chunks = path.stem.replace("_", " "), None, [], []

    def flush():
        body = "\n".join(lines).strip()
        if heading and body:
            chunks.append(Chunk(f"{path.stem}#{_slug(heading)}", path.name, title, heading, body))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    flush()
    if not chunks:   # a document without "## " sections = one chunk
        body = path.read_text(encoding="utf-8").strip()
        if body:
            chunks.append(Chunk(path.stem, path.name, title, title, body))
    return chunks


def chunk_documents(paths: list[Path]) -> list[Chunk]:
    return [c for p in paths for c in chunk_document(p)]


class Embedder:
    """Turns text into meaning-vectors, locally. Loads the model once (~1-2 s)."""

    def __init__(self, model_name: str = EMBED_MODEL):
        from fastembed import TextEmbedding   # imported here: only needed when embedding
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(MODELS_DIR))
        self.load_secs = time.perf_counter() - t

    @property
    def _e5(self) -> bool:
        # e5 models were trained with "query: " / "passage: " in front of the text and
        # work noticeably worse without them. Other models don't use prefixes.
        return "e5" in self.model_name.lower()

    def _embed(self, texts: list[str]) -> np.ndarray:
        """-> array (len(texts), dim), each row scaled to length 1 so that a plain
        dot product IS the cosine similarity."""
        vecs = np.array(list(self._model.embed(texts)), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """The documents (chunks) - done once, when the knowledge base is built."""
        return self._embed([f"passage: {t}" for t in texts] if self._e5 else texts)

    def embed_query(self, text: str) -> np.ndarray:
        """The caller's question - done on every turn, so it must be fast."""
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"query: {t}" for t in texts] if self._e5 else texts)
