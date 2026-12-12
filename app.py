"""Offline Streamlit care desk for Part E4."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL, hash_embed, mock_answer
from rag import (
    ARTICLES_PATH,
    CHOICE_PATH,
    SYSTEM_PROMPT,
    _embed_chunks,
    _prompt,
    _rank,
    chunk_articles,
)


@st.cache_resource
def load_chunk_store():
    articles = pd.read_csv(ARTICLES_PATH, dtype=str, keep_default_na=False)
    chunks = chunk_articles(articles[["article_id", "text"]])
    chunk_embeddings = {
        strategy: _embed_chunks(strategy_chunks)
        for strategy, strategy_chunks in chunks.items()
    }
    return chunks, chunk_embeddings


@st.cache_resource
def load_selected_config():
    return json.loads(Path(CHOICE_PATH).read_text(encoding="utf-8"))


def answer_question(question):
    config = load_selected_config()
    chunks, embeddings = load_chunk_store()
    strategy = config["strategy"]
    order, similarities = _rank(hash_embed(question), embeddings[strategy])
    if similarities[order[0]] < config["threshold"]:
        return FALLBACK
    selected = order[: config["k"]]
    prompt = _prompt(
        SYSTEM_PROMPT,
        [chunks[strategy][index]["text"] for index in selected],
        question,
    )
    return mock_answer(prompt)


st.title("Airtel Care and Retention Desk")
question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        outcome = answer_question(question)
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)

    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.history.append({"question": question, "outcome": outcome})

if "history" not in st.session_state:
    st.session_state.history = []
st.sidebar.markdown("## Care desk history")
for entry in st.session_state.history:
    st.sidebar.markdown(f"**Question:** {entry['question']}\n\n**Outcome:** {entry['outcome']}")
    st.sidebar.divider()
