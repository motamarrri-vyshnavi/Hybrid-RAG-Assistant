
"""Streamlit front-end for the Gemini + FAISS hybrid RAG system.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from pathlib import Path

import streamlit as st

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS, MAX_FILE_SIZE_BYTES
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.store import VectorStore


# ---------------------------------------------------------
# Application configuration
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

log = logging.getLogger(__name__)

st.set_page_config(
    page_title="Invest Telangana RAG Assistant",
    page_icon="📚",
    layout="wide",
)

BASE = Settings.from_env()

MAX_CHAT_MESSAGES = 20


# ---------------------------------------------------------
# Cached resources
# ---------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    """Create and cache the vector store."""

    return VectorStore(Path(index_dir), dim)


@st.cache_resource(show_spinner=False)
def get_client(
    api_key: str,
    embed_model: str,
    gen_model: str,
    dim: int,
) -> GeminiClient:
    """Create and cache the Gemini client."""

    settings = replace(
        BASE,
        api_key=api_key,
        embed_model=embed_model,
        gen_model=gen_model,
        embed_dim=dim,
    )

    return GeminiClient(settings)


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def safe_filename(filename: str) -> str:
    """Remove directory components and unsafe filename characters."""

    filename = filename.replace("\\", "/")
    filename = Path(filename).name

    filename = re.sub(
        r"[^A-Za-z0-9._ -]",
        "_",
        filename,
    )

    filename = filename.strip(" .")

    if not filename or filename in {".", ".."}:
        raise ValueError("Invalid uploaded filename.")

    return filename


def validate_upload(uploaded_file) -> str:
    """Validate uploaded filename, extension and file size."""

    filename = safe_filename(uploaded_file.name)
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension or 'unknown'}"
        )

    if uploaded_file.size <= 0:
        raise ValueError("Uploaded file is empty.")

    if uploaded_file.size > MAX_FILE_SIZE_BYTES:
        raise ValueError("File size exceeds the 50 MB limit.")

    return filename


def render_sources(sources: list[dict]) -> None:
    """Display retrieved document sources."""

    if not sources:
        return

    with st.expander(f"📎 Sources ({len(sources)})"):

        for source in sources:

            page = (
                f" · page {source['page']}"
                if source.get("page") is not None
                else ""
            )

            ranks = (
                f"dense #{source.get('dense_rank') or '–'} "
                f"· BM25 #{source.get('bm25_rank') or '–'}"
            )

            st.markdown(
                f"**[{source.get('n', '?')}] "
                f"{source.get('source', 'Unknown document')}**{page}"
            )

            st.caption(
                f"Score: {source.get('score', 0)} · {ranks}"
            )

            preview = source.get("text", "")

            st.write(
                preview[:700] + ("…" if len(preview) > 700 else "")
            )

            st.divider()


def get_source_data(hits) -> list[dict]:
    """Convert retrieval hits into source dictionaries."""

    return [
        hit.to_dict(index)
        for index, hit in enumerate(hits, start=1)
    ]


def save_uploaded_file(uploaded_file, filename: str) -> Path:
    """Save a validated upload inside the uploads directory."""

    BASE.uploads_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = BASE.uploads_dir / filename

    destination.write_bytes(uploaded_file.getvalue())

    return destination


# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------

ss = st.session_state

ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])


# ---------------------------------------------------------
# Initialize vector store
# ---------------------------------------------------------

try:
    store = get_store(
        str(BASE.index_dir),
        BASE.embed_dim,
    )

except Exception:
    log.exception("Vector store initialization failed.")

    st.error(
        "Unable to initialize the document index. "
        "Check your application logs."
    )

    st.stop()


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:

    st.title("📚 Invest Telangana RAG Assistant")

    # -----------------------------------------------------
    # Gemini configuration
    # -----------------------------------------------------

    st.subheader("🔑 Gemini API")

    api_key_input = st.text_input(
        "Gemini API key",
        type="password",
        placeholder=(
            "Loaded from .env"
            if BASE.api_key
            else "Enter your Gemini API key"
        ),
    )

    api_key = api_key_input.strip() or BASE.api_key

    gen_model = st.text_input(
        "Generation model",
        value=BASE.gen_model,
    ).strip()

    client = None

    if api_key and gen_model:

        try:
            client = get_client(
                api_key,
                BASE.embed_model,
                gen_model,
                BASE.embed_dim,
            )

        except Exception:
            log.exception("Gemini client initialization failed.")

            st.error(
                "Unable to initialize Gemini. "
                "Check your API configuration."
            )

    else:
        st.warning(
            "Enter your Gemini API key and generation model "
            "to use the assistant."
        )

    # -----------------------------------------------------
    # Document upload
    # -----------------------------------------------------

    st.subheader("📥 Upload documents")

    files = st.file_uploader(
        "Upload PDF, DOCX, TXT or MD files",
        type=[
            extension.lstrip(".")
            for extension in sorted(SUPPORTED_EXTENSIONS)
        ],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )

    # -----------------------------------------------------
    # Fixed chunking configuration
    # -----------------------------------------------------

    with st.expander("⚙️ Fixed chunking settings"):

        chunk_size = st.slider(
            "Chunk size (characters)",
            min_value=200,
            max_value=3000,
            value=min(max(BASE.chunk_size, 200), 3000),
            step=100,
        )

        max_overlap = min(500, chunk_size - 1)

        chunk_overlap = st.slider(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=max_overlap,
            value=min(BASE.chunk_overlap, max_overlap),
            step=10,
        )

        force = st.checkbox(
            "Force re-ingest unchanged files",
            value=False,
        )

    # -----------------------------------------------------
    # Document ingestion
    # -----------------------------------------------------

    if st.button(
        "Ingest documents",
        type="primary",
        disabled=not (files and client),
        use_container_width=True,
    ):

        cfg = replace(
            BASE,
            api_key=api_key,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        try:
            ingestor = IngestionPipeline(
                store,
                client,
                cfg,
            )

            progress_bar = st.progress(0.0)
            ingestion_log = []

            total_files = len(files)

            successful = 0
            skipped = 0
            failed = 0

            for file_index, uploaded_file in enumerate(files):

                filename = uploaded_file.name

                try:
                    safe_name = validate_upload(uploaded_file)

                    destination = save_uploaded_file(
                        uploaded_file,
                        safe_name,
                    )

                    def update_progress(
                        stage: str,
                        fraction: float,
                        current_index: int = file_index,
                        current_name: str = safe_name,
                    ) -> None:

                        fraction = min(
                            max(fraction, 0.0),
                            1.0,
                        )

                        overall_progress = (
                            current_index + fraction
                        ) / total_files

                        progress_bar.progress(
                            overall_progress,
                            text=f"{current_name}: {stage}",
                        )

                    result = ingestor.ingest_path(
                        destination,
                        force=force,
                        progress=update_progress,
                    )

                    if result.status == "ingested":
                        successful += 1
                        icon = "✅"

                    elif result.status == "skipped":
                        skipped += 1
                        icon = "⏭️"

                    else:
                        failed += 1
                        icon = "❌"

                    ingestion_log.append(
                        f"{icon} {result.name}: "
                        f"{result.status} "
                        f"({result.n_chunks} chunks)"
                    )

                except Exception as exc:
                    failed += 1

                    log.exception(
                        "Ingestion failed for %s",
                        filename,
                    )

                    ingestion_log.append(
                        f"❌ {filename}: "
                        f"{type(exc).__name__}: {exc}"
                    )

            progress_bar.progress(1.0, text="Ingestion completed.")

            ss.ingest_log = ingestion_log

            ss.ingest_log.append(
                f"Summary: {successful} successful, "
                f"{skipped} skipped, {failed} failed."
            )

            ss.uploader_key += 1

            st.rerun()

        except Exception:
            log.exception("Unable to initialize ingestion.")

            st.error(
                "Unable to start document ingestion. "
                "Check the application logs."
            )

    # Display ingestion results.

    if ss.ingest_log:

        st.subheader("Ingestion results")

        for line in ss.ingest_log:
            st.caption(line)

    # -----------------------------------------------------
    # Indexed documents
    # -----------------------------------------------------

    st.subheader("🗂️ Indexed documents")

    try:
        stats = store.stats()

        st.caption(
            f"{stats['documents']} documents · "
            f"{stats['chunks']} chunks · "
            f"Dimension: {stats['dim']}"
        )

        documents = store.list_documents()

        if not documents:
            st.info("No documents indexed yet.")

        for document in documents:

            col1, col2 = st.columns([5, 1])

            col1.markdown(
                f"**{document['name']}**"
            )

            col1.caption(
                f"{document['n_chunks']} chunks"
            )

            if col2.button(
                "🗑️",
                key=f"delete_{document['doc_id']}",
                help="Delete this document",
            ):

                try:
                    store.delete_document(document["name"])

                    # Remove only a file directly inside uploads_dir.
                    filename = document["name"]

                    if (
                        filename == Path(filename).name
                        and "/" not in filename
                        and "\\" not in filename
                    ):
                        upload_path = BASE.uploads_dir / filename

                        try:
                            if upload_path.is_file():
                                upload_path.unlink()

                        except OSError:
                            log.exception(
                                "Could not remove uploaded file: %s",
                                upload_path,
                            )

                            st.warning(
                                "Document was removed from the index, "
                                "but its uploaded file could not be deleted."
                            )

                    st.success("Document deleted successfully.")
                    st.rerun()

                except Exception:
                    log.exception("Document deletion failed.")

                    st.error(
                        "Unable to delete the document. "
                        "Check the application logs."
                    )

    except Exception:
        log.exception("Could not load indexed documents.")

        st.error("Unable to load document index information.")

        stats = {
            "documents": 0,
            "chunks": 0,
            "dim": BASE.embed_dim,
        }

    # -----------------------------------------------------
    # Reload index
    # -----------------------------------------------------

    if st.button(
        "↻ Reload index from disk",
        use_container_width=True,
    ):

        try:
            store.reload()
            st.success("Index reloaded successfully.")
            st.rerun()

        except Exception:
            log.exception("Index reload failed.")

            st.error("Unable to reload the index.")

    # -----------------------------------------------------
    # Hybrid retrieval configuration
    # -----------------------------------------------------

    st.subheader("🔎 Hybrid retrieval")

    top_k = st.slider(
        "Top-K chunks",
        min_value=1,
        max_value=15,
        value=min(max(BASE.top_k, 1), 15),
    )

    alpha = st.slider(
        "Dense ↔ BM25 weight",
        min_value=0.0,
        max_value=1.0,
        value=min(max(BASE.alpha, 0.0), 1.0),
        step=0.05,
        help="1.0 = dense only, 0.0 = BM25 only",
    )

    fusion = st.selectbox(
        "Fusion method",
        options=["rrf", "weighted"],
        index=0 if BASE.fusion == "rrf" else 1,
    )

    rewrite = st.checkbox(
        "Rewrite follow-up questions",
        value=True,
    )

    # -----------------------------------------------------
    # Clear conversation
    # -----------------------------------------------------

    if st.button(
        "🧹 Clear chat",
        use_container_width=True,
    ):
        ss.messages = []
        st.rerun()


# ---------------------------------------------------------
# Main chat interface
# ---------------------------------------------------------

st.header("Invest Telangana Global Summit 2026")

st.caption(
    "Fixed chunking · Gemini embeddings · FAISS · "
    "BM25 hybrid retrieval"
)

# Display existing conversation.

for message in ss.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            render_sources(message["sources"])


# ---------------------------------------------------------
# Document availability
# ---------------------------------------------------------

has_docs = stats["chunks"] > 0

if not has_docs:

    st.info(
        "No documents indexed yet. "
        "Upload your documents using the sidebar."
    )


# ---------------------------------------------------------
# Chat input
# ---------------------------------------------------------

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=not (client and has_docs),
)


# ---------------------------------------------------------
# Question answering
# ---------------------------------------------------------

if question:

    question = question.strip()

    if question:

        # Capture previous conversation before adding
        # the current question.

        history = [
            {
                "role": message["role"],
                "content": message["content"],
            }
            for message in ss.messages[-MAX_CHAT_MESSAGES:]
        ]

        ss.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:
                cfg = replace(
                    BASE,
                    api_key=api_key,
                    gen_model=gen_model,
                    top_k=top_k,
                    alpha=alpha,
                    fusion=fusion,
                )

                rag = RAGPipeline(
                    store,
                    client,
                    cfg,
                )

                # Rewrite follow-up questions when enabled.

                with st.spinner("Retrieving relevant information..."):

                    search_question = (
                        rag.condense_question(question, history)
                        if rewrite and history
                        else question
                    )

                    hits = rag.retrieve(
                        search_question,
                        top_k=top_k,
                        alpha=alpha,
                        fusion=fusion,
                    )

                if search_question != question:

                    st.caption(
                        f"Searching for: {search_question}"
                    )

                # Handle empty retrieval results.

                if not hits:

                    answer = (
                        "I could not find relevant information "
                        "in the indexed documents."
                    )

                    st.info(answer)

                    sources = []

                else:

                    # Generate a streaming answer.

                    answer = st.write_stream(
                        rag.stream_answer(
                            question,
                            hits,
                            history,
                        )
                    )

                    sources = get_source_data(hits)

                    render_sources(sources)

                # Save assistant response.

                ss.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

                # Keep conversation history within a limit.

                ss.messages = ss.messages[-(MAX_CHAT_MESSAGES * 2):]

            except Exception:

                log.exception("Chat request failed.")

                error_message = (
                    "Your question could not be processed. "
                    "Please check your API configuration "
                    "and try again."
                )

                st.error(error_message)

                ss.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "sources": [],
                    }
                )

                ss.messages = ss.messages[-(MAX_CHAT_MESSAGES * 2):]
