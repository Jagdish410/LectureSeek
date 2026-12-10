import os

import streamlit as st

import llm
import rag

st.set_page_config(page_title="LectureSeek", page_icon="🎓")
st.title("🎓 LectureSeek")
st.caption("Ask a question and jump to the moment in the lecture that answers it.")


def setting(name):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except FileNotFoundError:
        pass
    return os.getenv(name, "")


@st.cache_resource(show_spinner="Preparing the lecture index...")
def build_index():
    chunks = rag.load_chunks()
    if not chunks:
        return [], None, None
    encode = rag.load_encoder()
    return chunks, rag.embed_chunks(chunks, encode), encode


chunks, vectors, encode = build_index()
if not chunks:
    st.warning("No transcripts found. Run ingest.py first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    k = st.slider("Excerpts to retrieve", 1, 8, 4)
    min_score = st.slider("Minimum similarity", 0.0, 1.0, 0.25, 0.05)
    st.write("**Lectures**")
    for title in sorted({c["title"] for c in chunks}):
        st.write("•", title)

question = st.text_input("Your question")
if question.strip():
    hits = [h for h in rag.search(question, chunks, vectors, encode, k) if h["score"] >= min_score]
    if not hits:
        st.info("I couldn't find this in the lectures.")
        st.stop()

    key, model = setting("LLM_API_KEY"), setting("LLM_MODEL")
    if key and model:
        try:
            with st.spinner("Writing the answer..."):
                st.markdown(llm.answer(question, hits, key, model, setting("LLM_BASE_URL")))
        except Exception as error:
            st.error(f"The language model call failed ({type(error).__name__}). Excerpts are below.")
    else:
        st.info("No language model is set up, so only the matching excerpts are shown.")

    st.subheader("Sources")
    for n, h in enumerate(hits, 1):
        label = f"[{n}] {h['title']} · {rag.timestamp(h['start'])} · similarity {h['score']:.2f}"
        with st.expander(label):
            st.write(h["text"])
            if h["url"]:
                st.link_button("Watch from here", rag.moment_link(h["url"], h["start"]))
