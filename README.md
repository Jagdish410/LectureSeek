# 🎓 LectureSeek

Ask questions about your lecture videos and jump straight to the moment that answers them.

**Live demo:** [lectureseek.streamlit.app](https://lectureseek.streamlit.app/)

Type a question in plain words. LectureSeek finds lecture passages that match its *meaning*, not just the keywords, shows them with timestamps, and can optionally generate a short answer with citations.

## How it works

```text
Lecture audio/video
   ↓
faster-whisper transcription (timestamped segments)
   ↓
Overlapping chunks (~120 words)
   ↓
MiniLM embeddings (cached on disk)
   ↓
Cosine-similarity search + similarity threshold
   ↓
Timestamped excerpts → optional LLM answer with citations
```

**1. Transcription (`ingest.py`).** faster-whisper (`base` model, CPU, int8) converts audio/video in `media/` into timestamped segments saved as JSON. Lectures that already have a transcript are skipped, so new lectures can be added incrementally.

**2. Chunking (`rag.py`).** Segments are grouped into chunks of about 120 words. The last segment of each chunk is repeated at the start of the next, so an explanation that crosses a boundary is not cut in half. Every chunk keeps its lecture title and start/end time, which is what makes timestamped results possible.

**3. Embeddings.** Each chunk is converted into a vector with `sentence-transformers/all-MiniLM-L6-v2`, so passages with similar meaning end up close together even when they use different words. Vectors are normalized and cached on disk, keyed by a hash of the model name and chunk text, so unchanged chunks are never re-embedded.

**4. Retrieval.** The question is embedded with the same model and compared with every chunk by cosine similarity (computed using a dot product on normalized embeddings). Chunks are ranked, and only those above the minimum-similarity threshold are returned, up to the chosen number of excerpts. If nothing passes, the app says it found no sufficiently relevant match instead of showing unrelated text. Both settings are in the sidebar (1–8 excerpts, adjustable threshold).

**5. Answer generation (`llm.py`, optional).** The retrieved excerpts are sent to any OpenAI-compatible API (OpenAI, Gemini, Ollama). The prompt tells the model to answer only from the excerpts, cite them as `[1]`, `[2]`, say so when the excerpts don't contain the answer, and treat the excerpt text as source material rather than instructions. If there is no API key or the call fails, the excerpts are still displayed.

**6. Timestamp links.** Each result shows its lecture and time. For YouTube videos the link uses `?t=<seconds>`, so one click opens the video at that moment.

## Results

Sample benchmark: **4 sample lectures** (written for testing) and **40 hand-written questions**. A hit means a returned chunk is from the expected lecture and covers the labelled timestamp.

| Metric | Result |
|---|---:|
| Lectures | 4 |
| Chunks | 32 |
| Questions | 40 |
| Hit@1 | 78% (31/40) |
| Hit@3 | 90% (36/40) |
| Hit@5 | 95% (38/40) |
| MRR@5 | 0.83 |
| Median search latency | 11 ms |

**Limitations**
- These are results on a small sample benchmark, not general accuracy. Only retrieval is measured, not LLM answer quality.
- Search compares the question against every chunk in memory, so it suits small to medium collections.
- Timestamp links work for YouTube only. Whisper `base` may misrecognize technical terms.

## Run locally

```bash
git clone https://github.com/Jagdish410/semantic-search-engine.git
cd semantic-search-engine
pip install -r requirements.txt
streamlit run app.py
```

## Configuration and usage

**Add your own lectures**
1. Put audio/video files you are allowed to use in `media/`.
2. Run `pip install -r requirements-ingest.txt` then `python ingest.py`.
3. Optional: add `media/links.json` for timestamped YouTube links, e.g. `{ "lecture1.mp4": "https://www.youtube.com/watch?v=..." }`.
4. Restart the app to rebuild the index.

**Optional LLM answers**
Set `LLM_API_KEY` and `LLM_MODEL` (plus `LLM_BASE_URL` for Gemini or Ollama) as environment variables or in `.streamlit/secrets.toml`. Never commit secrets.

**Evaluate on your own data**
Add entries to `data/questions.json` (`question`, exact lecture `title`, and a `time` in seconds inside a relevant passage), then use the Evaluation tab or run `python evaluate.py`.

## Tech stack

Python · Streamlit · faster-whisper · Sentence-Transformers · NumPy · OpenAI-compatible API
