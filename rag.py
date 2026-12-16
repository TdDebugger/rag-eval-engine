import os
import time
import numpy as np
from google import genai

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KB_PATH = os.path.join(BASE_DIR, "knowledge_base.txt")


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    cleaned = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        start += chunk_size - overlap
    return chunks


class RAGEngine:
    def __init__(self, chunk_size: int = 400, overlap: int = 80, min_score: float = 0.45):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY environment variable first.")
        self.client = genai.Client(api_key=api_key)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_score = min_score
        self.chunks: list[str] = []
        self.embeddings: np.ndarray | None = None

    def _embed(self, texts: list[str]) -> np.ndarray:
        res = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
        )
        vecs = np.array([e.values for e in res.embeddings], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
        return vecs / norms

    def index_file(self, filepath: str = DEFAULT_KB_PATH) -> int:
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        self.chunks = chunk_text(text, self.chunk_size, self.overlap)
        self.embeddings = self._embed(self.chunks)
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[int, float, str]]:
        if self.embeddings is None or not self.chunks:
            raise RuntimeError("Knowledge base not indexed. Call index_file() first.")
        q_vec = self._embed([query])[0]
        scores = self.embeddings @ q_vec
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i]), self.chunks[i]) for i in top_indices]

    def ask(self, query: str, top_k: int = 2) -> dict:
        t0 = time.perf_counter()
        results = self.retrieve(query, top_k=top_k)
        best_score = results[0][1]

        if best_score < self.min_score:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "answer": "Refused: Insufficient confidence in the knowledge base to answer safely.",
                "citations": [],
                "top_score": round(best_score, 3),
                "latency_ms": latency_ms,
                "refused": True,
            }

        context_block = "\n\n".join(
            [f"[Chunk {idx} | score={score:.2f}]: {chunk}" for idx, score, chunk in results]
        )
        prompt = (
            "Answer the question using ONLY the provided context. "
            "Cite chunk numbers like [Chunk 0] in your answer.\n\n"
            f"Context:\n{context_block}\n\nQuestion: {query}"
        )

        resp = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "answer": resp.text.strip(),
            "citations": [f"Chunk {idx} ({score:.2f})" for idx, score, _ in results],
            "top_score": round(best_score, 3),
            "latency_ms": latency_ms,
            "refused": False,
        }


if __name__ == "__main__":
    engine = RAGEngine()
    count = engine.index_file()
    print(f"Indexed {count} chunks.")
    question = input("Ask a technical question: ")
    print(engine.ask(question))