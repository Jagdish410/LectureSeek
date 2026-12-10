import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import rag


def fake_encode(texts):
    return [np.array([t.count("cat") + 0.01, t.count("dog") + 0.01]) for t in texts]


def segs(words):
    return [{"start": i, "end": i + 1, "text": w} for i, w in enumerate(words)]


def test_chunks_overlap_and_keep_everything():
    chunks = rag.chunk_segments(segs(["a", "b", "c", "d"]), max_words=2)
    assert [c["text"] for c in chunks] == ["a b", "b c", "c d"]


def test_search_ranks_best_first_and_cache_is_reused(tmp_path):
    chunks = [{"text": "dog dog"}, {"text": "cat cat"}]
    vectors = rag.embed_chunks(chunks, fake_encode, tmp_path)

    def fail(texts):
        raise AssertionError("should use the cache")

    assert np.allclose(rag.embed_chunks(chunks, fail, tmp_path), vectors)
    assert rag.search("cat", chunks, vectors, fake_encode, 1)[0]["text"] == "cat cat"


def test_links():
    assert rag.moment_link("https://youtu.be/x", 65).endswith("?t=65s")
    assert rag.timestamp(3665) == "1:01:05"
