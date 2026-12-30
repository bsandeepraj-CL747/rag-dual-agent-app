"""RAG pipeline: document parsing, chunking, embedding, vector storage and retrieval."""

import io
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from PyPDF2 import PdfReader


# ---------------------------------------------------------------------------
# Document parsing
# ---------------------------------------------------------------------------

def parse_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file given as bytes."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def parse_txt(file_bytes: bytes) -> str:
    """Decode a plain-text file."""
    return file_bytes.decode("utf-8", errors="replace")


def parse_document(file_name: str, file_bytes: bytes) -> str:
    """Route to the right parser based on file extension."""
    lower = file_name.lower()
    if lower.endswith(".pdf"):
        return parse_pdf(file_bytes)
    if lower.endswith(".txt"):
        return parse_txt(file_bytes)
    raise ValueError(f"Unsupported file type: {file_name}")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split *text* into overlapping chunks of roughly *chunk_size* characters.

    Returns a list of non-empty chunks.
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Embedding & vector store
# ---------------------------------------------------------------------------

class VectorStore:
    """Thin wrapper around FAISS for embedding, indexing and retrieval."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required. "
                "Install it with: pip install sentence-transformers"
            )
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.dimension) if faiss else None
        self.chunks: list[str] = []

    # -- indexing ------------------------------------------------------------

    def add_chunks(self, chunks: list[str]) -> None:
        """Embed *chunks* and add them to the FAISS index."""
        if not chunks:
            return
        embeddings = self.model.encode(chunks, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype="float32")
        if self.index is None:
            raise ImportError("faiss-cpu is required for the vector store.")
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    # -- retrieval -----------------------------------------------------------

    def search(self, query: str, top_k: int = 5) -> list[str]:
        """Return the *top_k* chunks most relevant to *query*."""
        if not self.chunks or self.index is None:
            return []
        query_vec = self.model.encode([query], show_progress_bar=False)
        query_vec = np.array(query_vec, dtype="float32")
        k = min(top_k, len(self.chunks))
        _, indices = self.index.search(query_vec, k)
        return [self.chunks[i] for i in indices[0] if 0 <= i < len(self.chunks)]

    # -- helpers -------------------------------------------------------------

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)


def build_context(relevant_chunks: list[str]) -> str:
    """Format retrieved chunks into a single context string for the agents."""
    if not relevant_chunks:
        return "(No relevant context found in the uploaded documents.)"
    parts = []
    for idx, chunk in enumerate(relevant_chunks, 1):
        parts.append(f"[Chunk {idx}]\n{chunk}")
    return "\n\n".join(parts)
