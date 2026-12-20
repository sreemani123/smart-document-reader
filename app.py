import json
from pathlib import Path
import streamlit as st
from src.config import config
from src.document_loader import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_service import RAGService
from src.exceptions import DocReaderError

st.set_page_config(page_title="Smart Document Reader", page_icon="📄", layout="wide")

HISTORY_FILE = Path(".cache/recent_searches.json")


def load_recent_searches() -> list[str]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_recent_search(query: str) -> None:
    history = load_recent_searches()
    if query in history:
        history.remove(query)
    history.insert(0, query)
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(history[:10], indent=2), encoding="utf-8")


def init_state():
    config.validate()
    if "doc_processor" not in st.session_state:
        st.session_state.doc_processor = DocumentProcessor()
    if "vector_manager" not in st.session_state:
        st.session_state.vector_manager = VectorStoreManager()
    if "rag_service" not in st.session_state:
        st.session_state.rag_service = RAGService(st.session_state.vector_manager)
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def render_sources(sources):
    if sources:
        with st.expander("📚 View Source Citations"):
            for idx, doc in enumerate(sources, start=1):
                src = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "?")
                st.markdown(f"**{idx}. {src} (Page {page})**")
                st.caption(doc.page_content[:300] + "...")


def export_chat_markdown(messages) -> str:
    lines = ["# Smart Document Reader — Chat Export\n"]
    for m in messages:
        role = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"### {role}\n{m['content']}\n")
    return "\n".join(lines)


def handle_query(prompt: str):
    if st.session_state.vector_store is None:
        st.warning("Upload and process at least one document in the sidebar first.")
        return

    save_recent_search(prompt)
    history_snapshot = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            token_stream, sources = st.session_state.rag_service.stream_answer(
                st.session_state.vector_store,
                prompt,
                history_snapshot
            )
            full_response = st.write_stream(token_stream)
            render_sources(sources)

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "sources": sources
            })
        except Exception as e:
            st.error(f"Generation Error: {e}")


def main():
    st.title("📄 Smart Document Reader")
    st.caption("Production RAG • Cached FAISS, Conversational Memory & Gemini Streaming")

    try:
        init_state()
    except ValueError as e:
        st.error(f"Configuration Error: {e}")
        st.stop()

    # Sidebar: Document Upload, Recent Searches & Chat Controls
    with st.sidebar:
        st.header("1. Document Workspace")
        uploaded_files = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True
        )

        if st.button("Process Documents", type="primary", use_container_width=True):
            with st.spinner("Validating, hashing & indexing..."):
                try:
                    batch_hash, chunks = st.session_state.doc_processor.process_files(uploaded_files)
                    store, from_cache = st.session_state.vector_manager.get_or_create_index(batch_hash, chunks)
                    st.session_state.vector_store = store
                    st.session_state.messages = []
                    status = "Loaded instantly from cache!" if from_cache else f"Indexed {len(chunks)} chunks."
                    st.success(status)
                except DocReaderError as e:
                    st.error(str(e))

        recent_searches = load_recent_searches()
        if recent_searches:
            st.divider()
            st.header("2. Recent Searches")
            for idx, past_query in enumerate(recent_searches):
                label = past_query if len(past_query) <= 38 else past_query[:35] + "..."
                if st.button(
                    f"🕒 {label}",
                    key=f"recent_{idx}",
                    help=past_query,
                    use_container_width=True,
                    disabled=st.session_state.vector_store is None
                ):
                    st.session_state.pending_prompt = past_query

        
        if st.session_state.messages:
            st.download_button(
                "Export Chat (.md)",
                data=export_chat_markdown(st.session_state.messages),
                file_name="chat_export.md",
                mime="text/markdown",
                use_container_width=True
            )
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Main Area: Horizontal Quick Action Chips (visible once a document is processed)
    if st.session_state.vector_store is not None:
        col1, col2, _ = st.columns([1.2, 1.4, 2.4])
        with col1:
            if st.button("✨ Summarize Document", use_container_width=True):
                st.session_state.pending_prompt = "Provide a structured executive summary of the uploaded documents."
        with col2:
            if st.button("📌 Extract Key Takeaways", use_container_width=True):
                st.session_state.pending_prompt = "List the top 5 key takeaways with page citations."
        st.divider()

    # Chat Feed
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                render_sources(msg["sources"])

    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        handle_query(queued)

    if user_prompt := st.chat_input("Ask a question or follow-up about your documents..."):
        handle_query(user_prompt)


if __name__ == "__main__":
    main()
