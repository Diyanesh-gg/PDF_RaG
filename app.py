import hashlib
import threading

import streamlit as st

from rag import Index, extract, luna

st.set_page_config(page_title="Folio | PDF chat", page_icon="📖")
state = st.session_state


@st.cache_resource
def pdf_lock():
    return threading.Lock()


def provider_controls():
    provider = st.selectbox("Answer provider", ["Local extracts", "Luna API", "Ollama"])
    model = ""
    ready = True
    if provider == "Luna API":
        st.caption(
            "Luna receives your question and selected PDF text. OCR and indexing stay local."
        )
        ready = all(luna.settings())
        if not ready:
            st.warning(
                "Fill in LUNA_API_KEY, LUNA_BASE_URL and LUNA_MODEL in .env, then reload."
            )
    elif provider == "Ollama":
        model = st.text_input("Ollama model").strip()
        ready = bool(model)
    return provider, model, ready


def library_controls():
    st.header("Your library")
    files = st.file_uploader("Add PDF documents", "pdf", accept_multiple_files=True)
    force = st.checkbox("Run OCR on every page")
    options = provider_controls()
    st.caption("Changing the library clears this conversation.")
    key = (force, [(f.name, hashlib.sha256(f.getbuffer()).digest()) for f in files])
    if state.get("key") == key and state.index and not isinstance(state.index, Index):
        state.index = Index(state.index.pages, state.index.warnings)
    if state.get("key") != key:
        state.history = []
        state.index = None
        state.key = key
    if st.button("Index PDFs", type="primary", disabled=not files):
        passages, warnings = [], []
        with pdf_lock():
            for f in files:
                with st.spinner(f"Reading {f.name}"):
                    parts, issues = extract(f.name, f.getvalue(), force)
                    passages.extend(parts)
                    warnings.extend(issues)
        state.index = Index(passages, warnings)
        state.history = []
    if state.index:
        st.metric("Indexed passages", len(state.index.pages))
        for warning in state.index.warnings:
            st.warning(warning)
    if st.button("Clear conversation"):
        state.history = []

    return options


def main():
    with st.sidebar:
        provider, model, ready = library_controls()
    st.title("Folio")
    st.caption("Ask your PDFs · Local search and page-level evidence")
    if not state.index:
        st.info("Add PDFs in the sidebar and select Index PDFs to start.")
    for question, answer in state.history:
        st.chat_message("user").text(question)
        st.chat_message("assistant").json(answer)
    if question := st.chat_input(
        "Ask a question or request a document summary",
        disabled=not state.index or not ready,
    ):
        st.chat_message("user").text(question)
        with st.spinner("Checking source passages"):
            answer = state.index.ask(question, model, use_luna=provider == "Luna API")
        state.history.append((question, answer))
        st.chat_message("assistant").json(answer)


if __name__ == "__main__":
    main()
