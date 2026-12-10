# Lecture Q\&A

Ask questions about lecture videos and jump to the moment that answers them.

## How it works

Whisper transcript → overlapping chunks → MiniLM embeddings (cached) → cosine
similarity search → LLM answer with numbered sources and timestamp links.

## Run

&#x20;   pip install -r requirements.txt
    streamlit run app.py


It starts with a small made-up demo transcript. Delete
`data/transcripts/demo.json` once you add real lectures.

## Add lectures

Put audio or video you are allowed to use in `media/`, then:

&#x20;   pip install -r requirements-ingest.txt
    python ingest.py


## Language model (optional)

Set `LLM\_API\_KEY` and `LLM\_MODEL` as environment variables or in
`.streamlit/secrets.toml`. For Gemini or Ollama also set `LLM\_BASE\_URL`.
Without a key the app shows the matching excerpts only. Never commit your key.

## Evaluate retrieval

Replace the sample in `data/questions.json` with your own questions, then run
`python evaluate.py`.

## 

