import json

import streamlit as st

from agentic_ai import run_assistant
from rag import build_retriever, evaluate_retrieval


st.set_page_config(page_title="SupportOps Copilot", page_icon="SC", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f6f2ea 0%, #eef5f1 100%);
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("SupportOps Copilot")
st.caption("An agentic support triage assistant with RAG, dual-model routing, and structured agent handoffs.")

with st.sidebar:
    st.header("Configuration")
    st.write("Choose the response mode and provide API keys via secrets or environment variables.")
    debug = st.toggle("Show structured traces", value=True)
    run_rag_eval = st.toggle("Run retrieval evaluation", value=False)
    user_question = st.text_area(
        "Support ticket or policy question",
        value="A customer cannot export invoices after upgrading to the Pro plan. What should support do?",
        height=140,
    )
    submit = st.button("Run assistant", type="primary")

col1, col2 = st.columns([1.2, 0.8], gap="large")

with col1:
    st.subheader("Answer")
    answer_box = st.empty()
    trace_box = st.empty()

with col2:
    st.subheader("Project Notes")
    st.markdown(
        """
        - Project type: real-world support operations assistant
        - Agents: triage agent + response agent
        - Models: Groq for fast triage, OpenRouter for synthesis
        - RAG corpus: 20 support docs under `data/corpus`
        """
    )
    if run_rag_eval:
        retriever = build_retriever()
        rows = evaluate_retrieval(retriever)
        st.dataframe(rows, use_container_width=True)

if submit and user_question.strip():
    retriever = build_retriever()
    result = run_assistant(user_question, retriever=retriever, debug=debug)
    # Plain support reply only (not JSON)
    answer_box.markdown(result["final_answer"])
    if debug:
        st.caption("Structured trace")
        trace_box.json(result["trace"])
        st.subheader("Agent messages")
        st.code(json.dumps(result["messages"], indent=2), language="json")


st.divider()
st.subheader("Architecture")
st.markdown(
    """
```mermaid
flowchart LR
    User --> UI[Streamlit UI]
    UI --> Router[Router / Intent Classifier]
    Router --> Triage[Groq Triage Agent]
    Router --> Retrieve[RAG Retriever]
    Retrieve --> Response[OpenRouter Response Agent]
    Triage --> Response
    Response --> UI
```
"""
)

