import os
import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

PERSIST_DIR = "chroma_db"

st.set_page_config(page_title="StudyBuddy AI", page_icon="🎓", layout="wide")

# ---------- styling ----------
st.markdown(
    """
<style>
.block-container {padding-top: 1.5rem; max-width: 1000px;}
.hero {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
    padding: 2rem 2.2rem; border-radius: 20px; color: white;
    box-shadow: 0 10px 30px rgba(99,102,241,.35); margin-bottom: 1.2rem;
}
.hero h1 {margin: 0; font-size: 2.2rem; color: white;}
.hero p {margin: .4rem 0 0; opacity: .92; font-size: 1.05rem;}
.stat-card {
    background: rgba(139,92,246,.10); border: 1px solid rgba(139,92,246,.35);
    border-radius: 14px; padding: .9rem 1rem; text-align: center;
}
.stat-card .num {font-size: 1.6rem; font-weight: 700; color: #8b5cf6;}
.stat-card .lbl {font-size: .8rem; opacity: .8;}
.step {
    background: rgba(99,102,241,.08); border-left: 4px solid #8b5cf6;
    border-radius: 10px; padding: .8rem 1rem; margin-bottom: .6rem;
}
[data-testid="stChatMessage"] {
    border-radius: 16px; padding: .8rem 1rem; margin-bottom: .5rem;
    background: rgba(139,92,246,.06);
}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(139,92,246,.25);}
div.stButton > button {border-radius: 12px; font-weight: 600;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- cached resources ----------
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    print("LOADING FASTEMBED...", flush=True)
    model = FastEmbedEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )
    print("FASTEMBED LOADED!", flush=True)
    return model


@st.cache_resource
def get_llm():
    api_key = st.secrets["NVIDIA_API_KEY"].strip()

    return ChatNVIDIA(
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        nvidia_api_key=api_key
    )


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a friendly study assistant helping a college student.

Use ONLY the provided context to answer the question.
Explain clearly and simply, use bullet points or steps when helpful.

If the answer is not present in the context,
say: "I could not find the answer in the document."
""",
        ),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}\n"),
    ]
)


# ---------- helpers ----------
def build_vectorstore(uploaded_files, chunk_size, chunk_overlap):
    """Returns (vectorstore, collection, n_pages, n_chunks, error)."""
    embeddings = get_embeddings()

    h = hashlib.md5()
    for f in uploaded_files:
        h.update(f.name.encode())
        h.update(f.getvalue())
    h.update(f"{chunk_size}-{chunk_overlap}".encode())
    collection = "doc_" + h.hexdigest()[:20]

    vs = Chroma(
        collection_name=collection,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )
    existing = vs._collection.count()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    all_chunks, n_pages = [], 0
    for f in uploaded_files:
        suffix = os.path.splitext(f.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(f.getvalue())
            path = tmp.name
        try:
            loader = PyPDFLoader(path) if suffix == ".pdf" else TextLoader(path, encoding="utf-8")
            docs = loader.load()
        finally:
            os.remove(path)
        n_pages += len(docs)
        for d in docs:
            d.metadata["source"] = f.name
        all_chunks.extend(splitter.split_documents(docs))

    if not all_chunks:
        return None, collection, 0, 0, "No text found (scanned/image PDF?). Try a text-based PDF."
    if existing == 0:
       for i in range(0, len(all_chunks), 16):
        batch = all_chunks[i:i + 16]
        vs.add_documents(batch)

        print(
            f"Processed {min(i+16, len(all_chunks))}/{len(all_chunks)} chunks",
            flush=True
        )
    return vs, collection, n_pages, len(all_chunks), None


def get_retriever(vs, k, fetch_k, lambda_mult):
    return vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": max(fetch_k, k), "lambda_mult": lambda_mult},
    )


def render_sources(sources):
    with st.expander("📄 Sources used"):
        for s in sources:
            st.markdown(f"**{s['name']}** · page {s['page']}")
            st.caption(s["text"])


# ---------- state ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("vectorstore", None)
st.session_state.setdefault("active_doc", None)
st.session_state.setdefault("doc_names", [])
st.session_state.setdefault("stats", {"files": 0, "pages": 0, "chunks": 0})
st.session_state.setdefault("pending", None)

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("## 🎓 StudyBuddy AI")
    st.caption("Upload notes, textbooks or papers and chat with them.")

    st.markdown("### 📂 Your material")
    uploaded = st.file_uploader(
        "Drop PDF or TXT files here",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    process = st.button("🚀 Process documents", type="primary",
                        use_container_width=True, disabled=not uploaded)

    with st.expander("⚙️ Advanced settings"):
        chunk_size = st.slider("Chunk size", 300, 2000, 1000, 100)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, 50)
        k = st.slider("Chunks to retrieve (k)", 1, 10, 4)
        fetch_k = st.slider("MMR fetch_k", 5, 30, 10)
        lambda_mult = st.slider("MMR lambda", 0.0, 1.0, 0.5, 0.1,
                                help="Lower = more diverse chunks, higher = more relevant")

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- processing ----------
if process and uploaded:
    with st.spinner("📖 Reading, chunking and embedding... (big books take a bit the first time)"):
        vs, collection, n_pages, n_chunks, err = build_vectorstore(
            uploaded, chunk_size, chunk_overlap
        )
    if err:
        st.sidebar.error(err)
    else:
        if st.session_state.active_doc != collection:
            st.session_state.messages = []
        st.session_state.vectorstore = vs
        st.session_state.active_doc = collection
        st.session_state.doc_names = [f.name for f in uploaded]
        st.session_state.stats = {"files": len(uploaded), "pages": n_pages, "chunks": n_chunks}
        st.sidebar.success("Ready! Start asking 🎉")
        st.balloons()

# ---------- hero ----------
st.markdown(
    """
<div class="hero">
  <h1>🎓 StudyBuddy AI</h1>
  <p>Chat with your notes, textbooks & research papers. Get answers straight from your own material.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------- empty state ----------
if st.session_state.vectorstore is None:
    st.markdown("### How it works")
    st.markdown('<div class="step"><b>1.</b> Upload your PDF / TXT (notes, book, paper) from the sidebar 📂</div>', unsafe_allow_html=True)
    st.markdown('<div class="step"><b>2.</b> Click <b>Process documents</b> 🚀</div>', unsafe_allow_html=True)
    st.markdown('<div class="step"><b>3.</b> Ask anything: summaries, doubts, exam questions 💬</div>', unsafe_allow_html=True)
    st.stop()

# ---------- stats ----------
s = st.session_state.stats
c1, c2, c3 = st.columns(3)
for col, num, lbl in [(c1, s["files"], "Files"), (c2, s["pages"], "Pages"), (c3, s["chunks"], "Chunks indexed")]:
    col.markdown(f'<div class="stat-card"><div class="num">{num}</div><div class="lbl">{lbl}</div></div>',
                 unsafe_allow_html=True)
st.caption("📘 Active: " + ", ".join(st.session_state.doc_names))

# ---------- quick prompts ----------
st.markdown("#### ⚡ Quick study actions")
quick = {
    "📝 Summarize": "Give me a clear summary of this document.",
    "🔑 Key points": "List the key points and important concepts from this document.",
    "❓ Exam questions": "Give me 5 important exam questions with short answers based on this document.",
    "👶 Explain simply": "Explain the main topic of this document in very simple words with an example.",
}
qcols = st.columns(len(quick))
for col, (label, prompt_text) in zip(qcols, quick.items()):
    if col.button(label, use_container_width=True):
        st.session_state.pending = prompt_text

st.divider()

# ---------- chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🤖"):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

query = st.chat_input("Ask a question about your material...")
if st.session_state.pending:
    query = st.session_state.pending
    st.session_state.pending = None

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="🤖"):
        retriever = get_retriever(st.session_state.vectorstore, k, fetch_k, lambda_mult)
        with st.spinner("🔍 Searching your material..."):
            docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        final_prompt = PROMPT.invoke({"context": context, "question": query})

        def token_stream():
            for chunk in get_llm().stream(final_prompt):
                yield chunk.content

        try:
            answer = st.write_stream(token_stream())
        except Exception as e:
            answer = f"⚠️ LLM error: {e}"
            st.error(answer)

        sources = [
            {
                "name": os.path.basename(str(d.metadata.get("source", "document"))),
                "page": (d.metadata["page"] + 1) if isinstance(d.metadata.get("page"), int) else "-",
                "text": d.page_content[:400] + "...",
            }
            for d in docs
        ]
        render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})