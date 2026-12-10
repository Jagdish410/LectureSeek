# 🎓 LectureSeek

Ask questions about your lecture videos and jump straight to the moment that answers them.

**Live demo:** [lectureseek.streamlit.app](https://lectureseek.streamlit.app/)

Type a question in plain words. LectureSeek finds lecture passages that match its *meaning*, shows them with timestamps, and can optionally generate a short answer with citations.

## How it works

```text
Lecture audio/video → faster-whisper transcript → ~120-word overlapping chunks
→ MiniLM embeddings → cosine-similarity search → timestamped results
→ optional LLM answer with citations
```

- **Transcription (`ingest.py`):** faster-whisper (`base`, CPU, int8) turns media in `media/` into timestamped JSON transcripts.
- **Retrieval (`rag.py`):** chunks are embedded with `all-MiniLM-L6-v2` (cached on disk) and ranked by cosine similarity. A minimum-similarity threshold avoids returning unrelated passages.
- **Answers (`llm.py`):** optional. Any OpenAI-compatible API (OpenAI, Gemini, Ollama) answers only from the retrieved excerpts, with `[1]`, `[2]` citations. Without an API key, the excerpts are still shown.
- **Timestamps:** YouTube links open at the exact moment (`?t=<seconds>`).

## Results

Evaluated on 4 sample lectures and 40 hand-written questions. A hit means a returned chunk is from the expected lecture and covers the labelled timestamp.

| Metric | Result |
|---|---:|
| Chunks | 32 |
| Hit@1 | 78% (31/40) |
| Hit@3 | 90% (36/40) |
| Hit@5 | 95% (38/40) |
| MRR@5 | 0.83 |
| Median search latency | 11 ms |

**Caveats:** the lectures are sample texts made for testing, the benchmark is small, and only retrieval is measured, not LLM answer quality.

## Run locally

```bash
git clone https://github.com/Jagdish410/semantic-search-engine.git
cd semantic-search-engine
pip install -r requirements.txt
streamlit run app.py
```

## Add your own lectures

1. Put audio/video files you are allowed to use in `media/`.
2. Run:
   ```bash
   pip install -r requirements-ingest.txt
   python ingest.py
   ```
3. Optional: add `media/links.json` to get timestamped YouTube links:
   ```json
   { "lecture1.mp4": "https://www.youtube.com/watch?v=..." }
   ```
4. Restart the app to rebuild the index.

## Optional: LLM answers

Set `LLM_API_KEY` and `LLM_MODEL` (plus `LLM_BASE_URL` for Gemini or Ollama) as environment variables or in `.streamlit/secrets.toml`. Never commit secrets.

## Evaluate on your own data

Add entries to `data/questions.json`, then use the Evaluation tab or run `python evaluate.py`:

```json
[
  { "question": "How does gradient descent update the weights?",
    "title": "Machine Learning Fundamentals",
    "time": 95 }
]
```

## Limitations

- Search scans all chunks in memory, so it suits small to medium collections.
- Whisper `base` may misrecognize technical terms.
- Timestamp links work for YouTube only.

## Tech stack

Python · Streamlit · faster-whisper · Sentence-Transformers · NumPy · OpenAI-compatible API
