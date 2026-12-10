"""Measure retrieval: how often is the right lecture time in the top k?

Write your own questions in data/questions.json:
    [{"question": "...", "title": "...", "time": 95}]
"""
import json

import rag


def main():
    questions = json.loads((rag.DATA / "questions.json").read_text(encoding="utf-8"))
    chunks = rag.load_chunks()
    encode = rag.load_encoder()
    vectors = rag.embed_chunks(chunks, encode)
    for k in (1, 3, 5):
        found = sum(
            any(
                h["title"] == q["title"] and h["start"] <= q["time"] <= h["end"]
                for h in rag.search(q["question"], chunks, vectors, encode, k)
            )
            for q in questions
        )
        print(f"Hit@{k}: {found}/{len(questions)}")


if __name__ == "__main__":
    main()
