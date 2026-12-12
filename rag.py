"""Core retrieval logic: load transcripts, chunk them, embed, search."""
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def chunk_segments(segments, max_words=520, overlap=1):
    """Join transcript segments into chunks of about max_words words.

    The last `overlap` segments are repeated at the start of the next chunk,
    so an idea that crosses a boundary is not cut in half.
    """
    chunks, current, fresh = [], [], 0
    for seg in segments:
        current.append(seg)
        fresh += 1
        if sum(len(s["text"].split()) for s in current) >= max_words:
            chunks.append(_merge(current))
            current = current[-overlap:] if overlap else []
            fresh = 0
    if fresh:
        chunks.append(_merge(current))
    return chunks


def _merge(segments):
    return {
        "start": segments[0]["start"],
        "end": segments[-1]["end"],
        "text": " ".join(s["text"].strip() for s in segments),
    }


def load_chunks(folder=DATA / "transcripts"):
    chunks = []
    for path in sorted(Path(folder).glob("*.json")):
        lecture = json.loads(path.read_text(encoding="utf-8"))
        for chunk in chunk_segments(lecture["segments"]):
            chunk.update(title=lecture["title"], url=lecture.get("url", ""))
            chunks.append(chunk)
    return chunks


def load_encoder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    return lambda texts: model.encode(texts, normalize_embeddings=True)


def embed_chunks(chunks, encode, cache_dir=DATA / "cache"):
    """Embed only the chunks that are not already cached on disk."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        cache_dir / (hashlib.sha256((EMBED_MODEL + c["text"]).encode()).hexdigest() + ".npy")
        for c in chunks
    ]
    missing = [i for i, p in enumerate(paths) if not p.exists()]
    if missing:
        for i, vector in zip(missing, encode([chunks[i]["text"] for i in missing])):
            np.save(paths[i], np.asarray(vector, dtype=np.float32))
    return np.vstack([np.load(p) for p in paths])


def search(query, chunks, vectors, encode, k=4):
    """Return the k chunks with the highest cosine similarity to the query."""
    q = np.asarray(encode([query])[0], dtype=np.float32)
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q) + 1e-9)
    best = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


def timestamp(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def moment_link(url, seconds):
    """Link to the exact second of a YouTube video."""
    if "youtube.com" not in url and "youtu.be" not in url:
        return url
    return f"{url}{'&' if '?' in url else '?'}t={int(seconds)}s"
