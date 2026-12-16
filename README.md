# RAG-Eval-Engine — Grounded Q&A & Chunking Benchmark

Retrieval-Augmented Generation pipeline built with cosine-similarity vector search, source chunk citations, low-confidence hallucination refusal (`< 0.45` similarity), and an automated benchmark suite comparing chunk sizes.

## Tech Stack
- **AI & Vector Search:** Python, NumPy, Google GenAI (`gemini-embedding-001`, `gemini-2.5-flash`)
- **Testing & Ops:** Pytest, Docker

## Quickstart
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key"
python eval.py
```
Run `pytest` to execute the offline mocked unit test suite without API calls.
