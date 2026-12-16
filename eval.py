import statistics
from rag import RAGEngine

EVAL_CASES = [
    {
        "query": "How much does Redis caching cut URL redirect latency?",
        "expected_keyword": "3ms",
        "should_refuse": False,
    },
    {
        "query": "Which HTTP status code should an API return when rate limited?",
        "expected_keyword": "429",
        "should_refuse": False,
    },
    {
        "query": "What cosine similarity threshold prevents RAG hallucinations?",
        "expected_keyword": "0.45",
        "should_refuse": False,
    },
    {
        "query": "What is the recipe for butter chicken?",
        "expected_keyword": "",
        "should_refuse": True,
    },
    {
        "query": "Who won the FIFA World Cup in 2022?",
        "expected_keyword": "",
        "should_refuse": True,
    },
]

CONFIGS = [
    {"name": "Small Chunks (250 / 40)", "chunk_size": 250, "overlap": 40},
    {"name": "Medium Chunks (450 / 90)", "chunk_size": 450, "overlap": 90},
]


def run_benchmark() -> None:
    rows = []

    for cfg in CONFIGS:
        engine = RAGEngine(
            chunk_size=cfg["chunk_size"],
            overlap=cfg["overlap"],
            min_score=0.45,
        )
        num_chunks = engine.index_file()

        hits = 0
        correct_refusals = 0
        latencies = []

        for case in EVAL_CASES:
            res = engine.ask(case["query"], top_k=2)
            latencies.append(res["latency_ms"])

            if case["should_refuse"]:
                if res["refused"]:
                    correct_refusals += 1
            else:
                if (not res["refused"]) and (
                    case["expected_keyword"].lower() in res["answer"].lower()
                ):
                    hits += 1

        in_domain_total = sum(1 for c in EVAL_CASES if not c["should_refuse"])
        refusal_total = sum(1 for c in EVAL_CASES if c["should_refuse"])

        hit_rate = round((hits / in_domain_total) * 100, 1)
        refusal_rate = round((correct_refusals / refusal_total) * 100, 1)
        avg_latency = round(statistics.mean(latencies), 1)

        rows.append(
            f"| {cfg['name']} | {num_chunks} | {hit_rate}% ({hits}/{in_domain_total}) "
            f"| {refusal_rate}% ({correct_refusals}/{refusal_total}) | {avg_latency} ms |"
        )

    print("\n### Benchmark Results (Copy into README.md)\n")
    print("| Configuration | Chunks | Retrieval Accuracy | Refusal Accuracy | Avg Latency |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for row in rows:
        print(row)


if __name__ == "__main__":
    run_benchmark()
