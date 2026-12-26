"""Streamlit web UI for the Fleet SOP Assistant."""

import streamlit as st

from src.ask import ask_sop
from src.ingest import ingest_sop

st.set_page_config(page_title="Fleet SOP Assistant", page_icon="🚚")
st.title("🚚 Fleet SOP Assistant")
st.caption("Ask questions about your Fleet Standard Operating Procedures.")

with st.sidebar:
    st.header("Knowledge Base")
    if st.button("Re-index SOP Documents"):
        with st.spinner("Ingesting SOP documents..."):
            try:
                count = ingest_sop()
                st.success(f"Indexed {count} chunks into ChromaDB.")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about Fleet SOPs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching SOPs..."):
            try:
                answer, sources = ask_sop(prompt)
                st.markdown(answer)
                if sources:
                    with st.expander("View retrieved SOP sources"):
                        for i, chunk in enumerate(sources, start=1):
                            st.markdown(f"**Source {i}:**\n{chunk}")
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(f"Error: {exc}")
