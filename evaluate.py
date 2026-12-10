"""Measure retrieval quality: is the right lecture moment in the top k results?

Write your own questions in data/questions.json:
    [{"question": "...", "title": "...", "time": 95}]
"title" is the lecture title as shown in the app, and "time" is a second inside
the part of the lecture that answers the question.

Reports Hit@k (share of questions whose answer moment is in the top k),
MRR@5 (rewards ranking the right moment higher), and median search latency.
"""
import json
import statistics
import time

import rag

KS = (1, 3, 5)


def is_hit(hit, q):
    return hit["title"] == q["title"] and hit["start"] <= q["time"] <= hit["end"]


def main():
    questions = json.loads((rag.DATA / "questions.json").read_text(encoding="utf-8"))
    chunks = rag.load_chunks()
    encode = rag.load_encoder()
    vectors = rag.embed_chunks(chunks, encode)

    lengths = {}
    for c in chunks:
        lengths[c["title"]] = max(lengths.get(c["title"], 0), c["end"])
    hours = sum(lengths.values()) / 3600
    print(
        f"Corpus: {len(lengths)} lectures, {hours:.1f} h, "
        f"{len(chunks)} chunks, {len(questions)} questions"
    )

    top = max(KS)
    rag.search("warm up", chunks, vectors, encode, top)  # first call is slower

    ranks, latencies, misses = [], [], []
    for q in questions:
        start = time.perf_counter()
        results = rag.search(q["question"], chunks, vectors, encode, top)
        latencies.append(time.perf_counter() - start)
        rank = next((i for i, h in enumerate(results, 1) if is_hit(h, q)), None)
        ranks.append(rank)
        if rank is None:
            misses.append(q)

    for k in KS:
        found = sum(1 for r in ranks if r is not None and r <= k)
        print(f"Hit@{k}: {found}/{len(questions)} = {found / len(questions):.1%}")
    mrr = sum(1 / r for r in ranks if r) / len(questions)
    print(f"MRR@{top}: {mrr:.3f}")
    print(f"Median search latency: {statistics.median(latencies) * 1000:.0f} ms")

    if misses:
        print(f"\nMissed in the top {top}:")
        for q in misses:
            print(f"- {q['question']}  (expected: {q['title']} @ {q['time']}s)")


if __name__ == "__main__":
    main()
