"""Measure retrieval quality: is the right lecture moment in the top k results?

Write your own questions in data/questions.json:
    [{"question": "...", "title": "...", "time": 95}]
"title" is the lecture title as shown in the app, and "time" is a second inside
the part of the lecture that answers the question.

Reports Hit@k (share of questions whose answer moment is in the top k),
MRR@5 (rewards ranking the right moment higher), and median search latency.

Run it here with `python evaluate.py`, or from the Evaluation tab in the app.
"""
import json
import statistics
import time

import rag

KS = (1, 3, 5)


def is_hit(hit, q):
    return hit["title"] == q["title"] and hit["start"] <= q["time"] <= hit["end"]


def load_questions():
    return json.loads((rag.DATA / "questions.json").read_text(encoding="utf-8"))


def run(questions, chunks, vectors, encode):
    """Score every question and return the metrics as a dict."""
    lengths = {}
    for c in chunks:
        lengths[c["title"]] = max(lengths.get(c["title"], 0), c["end"])

    top = max(KS)
    rag.search("warm up", chunks, vectors, encode, top)  # first call is slower

    rows, latencies = [], []
    for q in questions:
        start = time.perf_counter()
        results = rag.search(q["question"], chunks, vectors, encode, top)
        latencies.append(time.perf_counter() - start)
        rank = next((i for i, h in enumerate(results, 1) if is_hit(h, q)), None)
        rows.append({"question": q["question"], "title": q["title"], "time": q["time"], "rank": rank})

    n = len(questions)
    return {
        "lectures": len(lengths),
        "hours": sum(lengths.values()) / 3600,
        "chunks": len(chunks),
        "questions": n,
        "hit": {k: sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n for k in KS},
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "median_ms": statistics.median(latencies) * 1000,
        "top": top,
        "rows": rows,
    }


def main():
    questions = load_questions()
    chunks = rag.load_chunks()
    encode = rag.load_encoder()
    vectors = rag.embed_chunks(chunks, encode)
    r = run(questions, chunks, vectors, encode)

    print(
        f"Corpus: {r['lectures']} lectures, {r['hours']:.1f} h, "
        f"{r['chunks']} chunks, {r['questions']} questions"
    )
    for k in KS:
        found = round(r["hit"][k] * r["questions"])
        print(f"Hit@{k}: {found}/{r['questions']} = {r['hit'][k]:.1%}")
    print(f"MRR@{r['top']}: {r['mrr']:.3f}")
    print(f"Median search latency: {r['median_ms']:.0f} ms")

    misses = [row for row in r["rows"] if row["rank"] is None]
    if misses:
        print(f"\nMissed in the top {r['top']}:")
        for q in misses:
            print(f"- {q['question']}  (expected: {q['title']} @ {q['time']}s)")


if __name__ == "__main__":
    main()
