import os

import streamlit as st

import evaluate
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


def ask_tab():
    question = st.text_input("Your question")
    if not question.strip():
        return
    hits = [h for h in rag.search(question, chunks, vectors, encode, k) if h["score"] >= min_score]
    if not hits:
        st.info("I couldn't find this in the lectures.")
        return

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


def evaluation_tab():
    st.write(
        "Checks how often the right lecture moment appears in the top results "
        "for the labelled questions in `data/questions.json`."
    )
    if not (rag.DATA / "questions.json").exists():
        st.info("No data/questions.json found.")
        return
    if not st.button("Run evaluation"):
        return
    with st.spinner("Scoring questions..."):
        r = evaluate.run(evaluate.load_questions(), chunks, vectors, encode)

    st.caption(
        f"{r['lectures']} lectures · {r['hours']:.1f} h · {r['chunks']} chunks · "
        f"{r['questions']} questions"
    )
    cols = st.columns(5)
    for col, kk in zip(cols, evaluate.KS):
        col.metric(f"Hit@{kk}", f"{r['hit'][kk]:.0%}")
    cols[3].metric(f"MRR@{r['top']}", f"{r['mrr']:.2f}")
    cols[4].metric("Median latency", f"{r['median_ms']:.0f} ms")

    misses = [row for row in r["rows"] if row["rank"] is None]
    if misses:
        st.write(f"**Missed in the top {r['top']}** ({len(misses)})")
        st.dataframe(
            [{"question": m["question"], "expected lecture": m["title"], "second": m["time"]} for m in misses],
        )
    else:
        st.success(f"Every question was found in the top {r['top']}.")


ask, evaluation = st.tabs(["Ask", "Evaluation"])
with ask:
    ask_tab()
with evaluation:
    evaluation_tab()
