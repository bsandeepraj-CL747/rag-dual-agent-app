"""Streamlit app — RAG + dual-agent prompt-style interface.

Upload PDF/TXT documents, ask a question, and see two differently-styled
agent responses side by side.
"""

import streamlit as st

from rag_pipeline import parse_document, chunk_text, VectorStore, build_context
from agents import ask_robert, ask_sana

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Dual-Agent App",
    page_icon="🤖",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "doc_names" not in st.session_state:
    st.session_state.doc_names = []

# ---------------------------------------------------------------------------
# Sidebar — document upload
# ---------------------------------------------------------------------------

st.sidebar.title("📄 Document Upload")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True,
)

if st.sidebar.button("Process Documents") and uploaded_files:
    with st.sidebar.status("Processing documents…", expanded=True) as status:
        vs = VectorStore()
        names: list[str] = []
        for uf in uploaded_files:
            st.write(f"Parsing **{uf.name}** …")
            text = parse_document(uf.name, uf.read())
            chunks = chunk_text(text)
            vs.add_chunks(chunks)
            names.append(uf.name)
        st.session_state.vector_store = vs
        st.session_state.doc_names = names
        status.update(
            label=f"✅ Indexed {vs.total_chunks} chunks from {len(names)} file(s)",
            state="complete",
        )

if st.session_state.doc_names:
    st.sidebar.success(
        f"**Indexed documents:** {', '.join(st.session_state.doc_names)}"
    )

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("🤖 RAG Dual-Agent App")
st.markdown(
    "Upload documents in the sidebar, then ask a question below. "
    "Two AI agents — **Robert** (analytical) and **Sana Querishi** "
    "(empathetic) — will answer using the same retrieved context, "
    "each in their own style."
)

question = st.text_input("💬 Ask a question about your documents:")

if question:
    vs: VectorStore | None = st.session_state.vector_store
    if vs is None or vs.total_chunks == 0:
        st.warning("Please upload and process at least one document first.")
    else:
        with st.spinner("Retrieving relevant context and generating responses…"):
            relevant = vs.search(question, top_k=5)
            context = build_context(relevant)

        # -- show retrieved context (collapsed) ------------------------------
        with st.expander("📚 Retrieved Context", expanded=False):
            st.markdown(context)

        # -- dual-agent responses side by side ------------------------------
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("🔬 Robert")
            st.caption("_Analytical · Concise · Data-driven_")
            with st.spinner("Robert is thinking…"):
                robert_answer = ask_robert(context, question)
            st.markdown(robert_answer)

        with col_b:
            st.subheader("💜 Sana Querishi")
            st.caption("_Empathetic · Detailed · Narrative_")
            with st.spinner("Sana is thinking…"):
                sana_answer = ask_sana(context, question)
            st.markdown(sana_answer)
