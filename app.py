import os
import tempfile
import re
import requests
from pathlib import Path

import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🔍",
    layout="wide",
)

RAG_PROMPT_TEMPLATE = """\
You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say: "I don't have enough information to answer that."
Be concise and factual. Cite the source when possible.

Context:
{context}

Question: {question}

Answer:"""

# ─────────────────────────────────────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────────────────────────────────────
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_count" not in st.session_state:
    st.session_state.doc_count = 0
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

# ─────────────────────────────────────────────────────────────────────────────
# Document Loaders
# ─────────────────────────────────────────────────────────────────────────────
def load_url(url: str) -> list[Document]:
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = re.sub(r"\s+", " ", soup.get_text(separator=" ")).strip()
    return [Document(page_content=text, metadata={"source": url})]


def load_uploaded_file(uploaded_file) -> list[Document]:
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            docs = PyPDFLoader(tmp_path).load()
        elif suffix == ".md":
            docs = UnstructuredMarkdownLoader(tmp_path).load()
        elif suffix == ".txt":
            docs = TextLoader(tmp_path, encoding="utf-8").load()
        else:
            return []
    finally:
        os.unlink(tmp_path)

    for doc in docs:
        doc.metadata["source"] = uploaded_file.name
    return docs


# ─────────────────────────────────────────────────────────────────────────────
# RAG Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def build_vectorstore(chunks: list[Document]) -> FAISS:
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        task_type="retrieval_document",
    )
    return FAISS.from_documents(chunks, embeddings)


def get_rag_chain(vectorstore: FAISS, top_k: int, temperature: float) -> RetrievalQA:
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=temperature,
        convert_system_message_to_human=True,
    )
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    # API key: prefer env var, fallback to manual input
    api_key = os.getenv("GOOGLE_API_KEY") or st.text_input(
        "Google AI API Key",
        type="password",
        help="Get your key at https://aistudio.google.com/app/apikey",
    )

    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
        st.success("API key loaded ✅", icon="🔑")
    else:
        st.warning("Add your GOOGLE_API_KEY to .env or enter it above.")

    st.divider()
    st.subheader("🔧 Chunking")
    chunk_size    = st.slider("Chunk Size",    200,  2000, 1000, step=100)
    chunk_overlap = st.slider("Chunk Overlap",   0,   500,  200, step=50)

    st.subheader("🔎 Retrieval")
    top_k       = st.slider("Top-K Results", 1, 10, 5)
    temperature = st.slider("LLM Temperature", 0.0, 1.0, 0.2, step=0.1)

    st.divider()
    st.caption("**Model:** Gemini 1.5 Flash\n\n**Embeddings:** models/embedding-001\n\n**Vector DB:** FAISS (local)")

    if st.session_state.vectorstore:
        st.divider()
        st.success(
            f"📚 Knowledge base active\n\n"
            f"{st.session_state.doc_count} doc(s) · {st.session_state.chunk_count} chunks"
        )
        if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
            st.session_state.vectorstore = None
            st.session_state.chat_history = []
            st.session_state.doc_count = 0
            st.session_state.chunk_count = 0
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Main UI
# ─────────────────────────────────────────────────────────────────────────────
st.title("🔍 RAG Assistant")
st.caption("Upload documents or paste URLs — then ask questions about your content.")

if not api_key:
    st.warning("👈 Enter your Google AI API key in the sidebar to get started.")
    st.stop()

# ── Document Ingestion ────────────────────────────────────────────────────────
with st.expander("📥 Add Documents", expanded=st.session_state.vectorstore is None):
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📁 Upload Files")
        uploaded_files = st.file_uploader(
            "PDF, TXT, or Markdown",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

    with col2:
        st.subheader("🌐 Web URLs")
        url_input = st.text_area(
            "One URL per line",
            placeholder="https://example.com/article\nhttps://another.com/page",
            height=130,
            label_visibility="collapsed",
        )

    build_btn = st.button(
        "⚡ Build Knowledge Base",
        type="primary",
        use_container_width=True,
        disabled=not (uploaded_files or url_input.strip()),
    )

if build_btn:
    all_docs = []
    errors = []

    with st.status("Building knowledge base...", expanded=True) as status:
        # Load files
        for f in uploaded_files:
            st.write(f"Loading {f.name}...")
            try:
                all_docs.extend(load_uploaded_file(f))
            except Exception as e:
                errors.append(f"{f.name}: {e}")

        # Load URLs
        for url in [u.strip() for u in url_input.splitlines() if u.strip()]:
            st.write(f"Scraping {url[:60]}...")
            try:
                all_docs.extend(load_url(url))
            except Exception as e:
                errors.append(f"{url}: {e}")

        if not all_docs:
            status.update(label="❌ No documents loaded", state="error")
            for err in errors:
                st.error(err)
            st.stop()

        # Chunk
        st.write(f"Chunking {len(all_docs)} document(s)...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(all_docs)

        # Embed + index
        st.write(f"Embedding {len(chunks)} chunks with Gemini...")
        st.session_state.vectorstore = build_vectorstore(chunks)
        st.session_state.doc_count   = len(all_docs)
        st.session_state.chunk_count = len(chunks)
        st.session_state.chat_history = []

        status.update(label=f"✅ Ready — {len(chunks)} chunks indexed!", state="complete")

    if errors:
        for err in errors:
            st.warning(f"⚠️ Skipped: {err}")

# ── Chat Interface ─────────────────────────────────────────────────────────────
if st.session_state.vectorstore:
    st.divider()

    # Render history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📎 Sources"):
                    for src in msg["sources"]:
                        st.write(f"• {src}")

    # New question
    user_q = st.chat_input("Ask something about your documents...")

    if user_q:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                chain  = get_rag_chain(st.session_state.vectorstore, top_k, temperature)
                result = chain.invoke({"query": user_q})
                answer = result["result"]
                sources = list({
                    doc.metadata.get("source", "unknown")
                    for doc in result["source_documents"]
                })

            st.markdown(answer)
            if sources:
                with st.expander("📎 Sources"):
                    for src in sources:
                        st.write(f"• {src}")

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

else:
    st.info("☝️ Add documents above and click **Build Knowledge Base** to get started.")
