"""Module 4: embeddings and a FAISS vector store (NumPy fallback if FAISS is missing)."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # keeps tests and light installs working
    faiss = None

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class Chunk:
    text: str
    doc: str
    page: int
    chunk_id: int


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity (vectors are normalised)


class Embedder:
    """Wraps a Sentence Transformers model; loaded lazily so imports stay fast."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def encode(self, texts: list) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


class VectorStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list = []
        self.vectors = None   # (n, d) float32, rows normalised
        self._index = None

    def __len__(self):
        return len(self.chunks)

    @property
    def doc_names(self) -> list:
        return sorted({c.doc for c in self.chunks})

    def _rebuild(self):
        self._index = None
        if faiss is not None and self.vectors is not None and len(self.vectors):
            self._index = faiss.IndexFlatIP(self.vectors.shape[1])  # inner product = cosine
            self._index.add(self.vectors)

    def add(self, chunks: list) -> None:
        if not chunks:
            return
        new = self.embedder.encode([c.text for c in chunks]).astype("float32")
        self.vectors = new if self.vectors is None else np.vstack([self.vectors, new])
        self.chunks.extend(chunks)
        self._rebuild()

    def remove_doc(self, doc: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.doc != doc]
        if len(keep) == len(self.chunks):
            return
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else None
        self._rebuild()

    def clear(self) -> None:
        self.chunks, self.vectors, self._index = [], None, None

    def search(self, query: str, k: int = 4) -> list:
        if not self.chunks:
            return []
        k = min(k, len(self.chunks))
        q = self.embedder.encode([query]).astype("float32")
        if self._index is not None:
            scores, ids = self._index.search(q, k)
            pairs = zip(ids[0], scores[0])
        else:
            sims = (self.vectors @ q[0])
            order = np.argsort(-sims)[:k]
            pairs = ((i, sims[i]) for i in order)
        return [Hit(self.chunks[int(i)], float(s)) for i, s in pairs if i >= 0]

    # ---- optional persistence (do not save confidential documents without permission) ----
    def save(self, folder: str) -> None:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]), encoding="utf-8")
        if self.vectors is not None:
            np.save(path / "vectors.npy", self.vectors)

    def load(self, folder: str) -> None:
        path = Path(folder)
        self.chunks = [Chunk(**c) for c in json.loads((path / "chunks.json").read_text(encoding="utf-8"))]
        self.vectors = np.load(path / "vectors.npy") if (path / "vectors.npy").exists() else None
        self._rebuild()
