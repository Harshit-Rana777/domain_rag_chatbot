"""Modules 3-6 glued together: ingest PDFs, retrieve chunks, generate a grounded answer."""
from dataclasses import dataclass, field

from document_loader import DocumentError, load_pdf
from llm_client import GeminiLLM
from prompt import FALLBACK, SYSTEM_PROMPT, build_prompt, is_fallback
from text_splitter import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, split_text
from vector_store import Chunk, Embedder, VectorStore


@dataclass
class Source:
    doc: str
    page: int
    score: float
    snippet: str


@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)
    grounded: bool = True   # False when the chatbot declined to answer


@dataclass
class IngestResult:
    indexed: dict = field(default_factory=dict)   # name -> {"pages": n, "chunks": n}
    errors: dict = field(default_factory=dict)    # name -> message


class RAGPipeline:
    def __init__(self, embedder=None, llm=None, chunk_size=DEFAULT_CHUNK_SIZE,
                 overlap=DEFAULT_OVERLAP, top_k=4, min_score=0.25):
        self.store = VectorStore(embedder or Embedder())
        self.llm = llm or GeminiLLM()
        self.chunk_size, self.overlap = chunk_size, overlap
        self.top_k, self.min_score = top_k, min_score

    # ---- ingestion ----
    def add_documents(self, files: list) -> IngestResult:
        """files: list of (filename, bytes). Re-uploading a name replaces the old version."""
        result = IngestResult()
        for name, data in files:
            try:
                pages = load_pdf(name, data)
            except DocumentError as exc:
                result.errors[name] = str(exc)
                continue
            self.store.remove_doc(name)
            chunks = []
            for p in pages:
                for piece in split_text(p.text, self.chunk_size, self.overlap):
                    chunks.append(Chunk(text=piece, doc=p.doc, page=p.page, chunk_id=len(chunks)))
            self.store.add(chunks)
            result.indexed[name] = {"pages": len(pages), "chunks": len(chunks)}
        return result

    def clear(self) -> None:
        self.store.clear()

    def is_empty(self) -> bool:
        return len(self.store) == 0

    # ---- retrieval ----
    def retrieve(self, question: str, top_k=None, min_score=None) -> list:
        hits = self.store.search(question, top_k or self.top_k)
        threshold = self.min_score if min_score is None else min_score
        return [h for h in hits if h.score >= threshold]

    # ---- generation ----
    def ask(self, question: str, top_k=None, min_score=None) -> Answer:
        if not question or not question.strip():
            return Answer("Please type a question.", grounded=False)
        hits = self.retrieve(question, top_k, min_score)
        if not hits:                       # nothing relevant: refuse without calling the LLM
            return Answer(FALLBACK, grounded=False)
        reply = self.llm.generate(build_prompt(question, hits), SYSTEM_PROMPT)
        if is_fallback(reply):
            return Answer(FALLBACK, grounded=False)
        return Answer(reply, self._sources(hits))

    @staticmethod
    def _sources(hits: list) -> list:
        best = {}
        for h in hits:                     # one entry per (document, page), best score kept
            key = (h.chunk.doc, h.chunk.page)
            if key not in best or h.score > best[key].score:
                best[key] = Source(h.chunk.doc, h.chunk.page, h.score, h.chunk.text[:300])
        return sorted(best.values(), key=lambda s: -s.score)
