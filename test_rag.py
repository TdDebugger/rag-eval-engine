import numpy as np
import pytest
from rag import RAGEngine, chunk_text


def test_chunk_text_overlap():
    text = "A" * 100 + "B" * 100
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    assert len(chunks) == 2
    assert chunks[0][-20:] == chunks[1][:20]


def test_chunk_text_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("sample text", chunk_size=50, overlap=50)


def test_retrieve_ranks_highest_similarity(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")
    engine = RAGEngine(chunk_size=100, overlap=20, min_score=0.5)
    engine.chunks = [
        "Redis cuts redirect latency to under 3ms.",
        "Multi-stage Docker builds keep images small.",
    ]
    engine.embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr(
        engine, "_embed", lambda texts: np.array(
            [[0.98, 0.02]], dtype=np.float32)
    )
    results = engine.retrieve("Redis latency", top_k=1)
    assert results[0][0] == 0
    assert "Redis" in results[0][2]


def test_ask_refuses_low_confidence_query(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")
    engine = RAGEngine(chunk_size=100, overlap=20, min_score=0.5)
    engine.chunks = ["Redis cuts redirect latency to under 3ms."]
    engine.embeddings = np.array([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(
        engine, "_embed", lambda texts: np.array(
            [[0.1, 0.1]], dtype=np.float32)
    )
    response = engine.ask("Who won the 1998 World Cup?")
    assert response["refused"] is True
    assert response["citations"] == []
