import os
import gc
import json
import time
import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

load_dotenv()

# best-effort override; the reliable way is .streamlit/config.toml
try:
    st._config.set_option("server.maxUploadSize", 1000)
except Exception:
    pass

PERSIST_DIR = "chroma_db"

# fixed internal settings (kept away from the user)
CHUNK_SIZE = 1800          # bigger chunks -> fewer API calls -> faster
CHUNK_OVERLAP = 200
MIN_CHUNK_CHARS = 40
EMBED_BATCH = 32
EMBED_WORKERS = 1          # local model: one worker is enough
EMBED_BATCH_TIMEOUT = 90   # seconds to wait for one batch before giving up
EMBED_TOTAL_TIMEOUT = 600  # seconds for the whole embedding stage
# All NVIDIA-hosted embedding models were retired (410 Gone), so embeddings now run
# locally on your PC (no API, no rate limits). NVIDIA is still used for the chat model.
LOCAL_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
FETCH_K = 20
LAMBDA_MULT = 0.5
DEPTH_TO_K = {"Concise": 3, "Balanced": 5, "Detailed": 8}

st.set_page_config(page_title="StudyBuddy AI", page_icon="🎓", layout="wide")

# ---------- styling ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {font-family: 'Inter', sans-serif;}
.block-container {padding-top: 1.5rem; max-width: 1050px;}

/* hero */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #312e81 100%);
    padding: 2.2rem 2.4rem; border-radius: 16px; color: #f8fafc;
    border: 1px solid rgba(129,140,248,.25);
    box-shadow: 0 8px 30px rgba(30,27,75,.35); margin-bottom: 1.4rem;
}
.hero::after {
    content: ""; position: absolute; right: -60px; top: -60px;
    width: 220px; height: 220px; border-radius: 50%;
    background: radial-gradient(circle, rgba(129,140,248,.35), transparent 70%);
}
.hero h1 {margin: 0; font-size: 2rem; font-weight: 700; color: #fff; letter-spacing: -.02em;}
.hero p {margin: .5rem 0 0; color: #c7d2fe; font-size: 1.02rem; max-width: 640px;}
.badge {
    display: inline-block; margin: .9rem .4rem 0 0; padding: .25rem .7rem;
    font-size: .74rem; font-weight: 500; color: #e0e7ff;
    background: rgba(129,140,248,.18); border: 1px solid rgba(129,140,248,.35);
    border-radius: 999px;
}

/* stat cards */
.stat-card {
    background: rgba(148,163,184,.07); border: 1px solid rgba(148,163,184,.25);
    border-top: 3px solid #6366f1;
    border-radius: 12px; padding: 1rem 1.1rem; text-align: left;
}
.stat-card .num {font-size: 1.7rem; font-weight: 700; color: #6366f1; line-height: 1.1;}
.stat-card .lbl {font-size: .74rem; opacity: .7; text-transform: uppercase; letter-spacing: .07em; margin-top: .2rem;}

/* how-it-works cards */
.feature {
    background: rgba(148,163,184,.07); border: 1px solid rgba(148,163,184,.22);
    border-radius: 14px; padding: 1.2rem 1.2rem; height: 100%;
}
.feature .n {
    width: 30px; height: 30px; border-radius: 50%; background: #6366f1; color: #fff;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: .9rem; margin-bottom: .6rem;
}
.feature h4 {margin: 0 0 .3rem; font-size: 1.02rem; font-weight: 600;}
.feature p {margin: 0; font-size: .88rem; opacity: .75;}

/* chat */
[data-testid="stChatMessage"] {
    border-radius: 12px; padding: .9rem 1.1rem; margin-bottom: .6rem;
    background: rgba(148,163,184,.06); border: 1px solid rgba(148,163,184,.18);
}

/* sidebar + buttons */
section[data-testid="stSidebar"] {border-right: 1px solid rgba(148,163,184,.25);}
div.stButton > button {
    border-radius: 10px; font-weight: 600; transition: all .15s ease;
    border: 1px solid rgba(148,163,184,.35);
}
div.stButton > button:hover {border-color: #6366f1; color: #6366f1; transform: translateY(-1px);}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5, #6366f1); color: #fff; border: none;
}
div.stButton > button[kind="primary"]:hover {color: #fff; box-shadow: 0 4px 14px rgba(99,102,241,.45);}
.section-title {font-size: 1.05rem; font-weight: 600; margin: .2rem 0 .6rem; letter-spacing: -.01em;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- cached resources ----------
class LocalEmbeddings(Embeddings):
    """Runs the embedding model locally with fastembed (ONNX, no torch, no API key)."""

    def __init__(self, name):
        from fastembed import TextEmbedding
        self.model = name
        self._m = TextEmbedding(model_name=name)

    def embed_documents(self, texts):
        return [list(map(float, v)) for v in self._m.embed(list(texts))]

    def embed_query(self, text):
        return list(map(float, next(iter(self._m.embed([text])))))


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~100 MB)...")
def get_embeddings():
    emb = LocalEmbeddings(LOCAL_EMBED_MODEL)
    emb.embed_query("warm up")
    print(f"[StudyBuddy] using local embedding model: {LOCAL_EMBED_MODEL}", flush=True)
    return emb


@st.cache_resource
def get_llm():
    api_key = st.secrets["NVIDIA_API_KEY"].strip()

    return ChatNVIDIA(
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        nvidia_api_key=api_key,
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
def log(msg):
    """Prints to the terminal so you can see exactly where it is."""
    print(f"[StudyBuddy {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_pdf_pages(path, name, report, lo, hi):
    """Reads a PDF page by page with live progress. Uses PyMuPDF if installed (much faster)."""
    docs = []
    try:
        import fitz  # PyMuPDF
        pdf = fitz.open(path)
        n = len(pdf)
        log(f"PyMuPDF opened {name}: {n} pages")
        for i in range(n):
            text = pdf[i].get_text()
            docs.append(Document(page_content=text, metadata={"source": name, "page": i}))
            report(lo + (hi - lo) * (i + 1) / n, f"Reading {name}... page {i + 1}/{n}")
        pdf.close()
        return docs
    except Exception as e:
        docs = []
        log(f"PyMuPDF unavailable ({type(e).__name__}: {e}); falling back to pypdf (slower)")

    from pypdf import PdfReader
    reader = PdfReader(path)
    n = len(reader.pages)
    log(f"pypdf opened {name}: {n} pages")
    for i in range(n):
        t0 = time.time()
        log(f"pypdf extracting page {i + 1}/{n}...")
        text = reader.pages[i].extract_text() or ""
        docs.append(Document(page_content=text, metadata={"source": name, "page": i}))
        if time.time() - t0 > 5:
            log(f"page {i + 1} was slow: {time.time() - t0:.1f}s")
        report(lo + (hi - lo) * (i + 1) / n, f"Reading {name}... page {i + 1}/{n}")
    return docs


def build_vectorstore(uploaded_files, progress=None):
    """Returns (vectorstore, collection, stats, error, warnings)."""

    def report(frac, text):
        if progress:
            progress(frac, text)

    report(0.01, "Loading embedding model...")
    embeddings = get_embeddings()
    warnings = []

    h = hashlib.md5()
    for f in uploaded_files:
        h.update(f.name.encode())
        h.update(f.getvalue())
    h.update(f"{CHUNK_SIZE}-{CHUNK_OVERLAP}-{getattr(embeddings, 'model', 'emb')}".encode())
    collection = "doc_" + h.hexdigest()[:20]

    os.makedirs(PERSIST_DIR, exist_ok=True)
    done_marker = os.path.join(PERSIST_DIR, f"{collection}.done")

    # ---- fast path: already processed before -> reuse saved index
    if os.path.exists(done_marker):
        try:
            with open(done_marker) as fh:
                saved = json.load(fh)
            vs = Chroma(
                collection_name=collection,
                persist_directory=PERSIST_DIR,
                embedding_function=embeddings,
            )
            if vs._collection.count() > 0:
                report(1.0, "Loaded from saved index")
                return vs, collection, saved, None, warnings
        except Exception:
            pass  # fall through and rebuild

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    # ---- load + split (each file isolated, so one bad file doesn't kill the run)
    all_chunks, n_pages, n_words = [], 0, 0
    for idx, f in enumerate(uploaded_files):
        nf = max(len(uploaded_files), 1)
        lo, hi = 0.02 + 0.06 * idx / nf, 0.02 + 0.06 * (idx + 1) / nf
        report(lo, f"Reading {f.name}...")
        log(f"Reading {f.name} ({len(f.getvalue()) / 1e6:.2f} MB)")
        suffix = os.path.splitext(f.name)[1].lower()
        path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(f.getvalue())
                path = tmp.name
            if suffix == ".pdf":
                docs = read_pdf_pages(path, f.name, report, lo, hi)
            else:
                docs = TextLoader(path, encoding="utf-8").load()
        except Exception as e:
            warnings.append(f"Skipped **{f.name}**: {type(e).__name__}: {e}")
            continue
        finally:
            if path and os.path.exists(path):
                os.remove(path)

        docs = [d for d in docs if d.page_content and d.page_content.strip()]
        if not docs:
            warnings.append(f"Skipped **{f.name}**: no readable text (scanned/image PDF?).")
            continue

        n_pages += len(docs)
        n_words += sum(len(d.page_content.split()) for d in docs)
        for d in docs:
            d.metadata["source"] = f.name
        report(0.08, f"Splitting {f.name} into chunks...")
        all_chunks.extend(splitter.split_documents(docs))
        del docs
        gc.collect()

    # drop blank / tiny chunks (useless for retrieval)
    all_chunks = [c for c in all_chunks
                  if c.page_content and len(c.page_content.strip()) >= MIN_CHUNK_CHARS]

    if not all_chunks:
        return None, collection, {}, "No readable text found. Try a text-based PDF.", warnings

    total = len(all_chunks)
    batches = [all_chunks[i:i + EMBED_BATCH] for i in range(0, total, EMBED_BATCH)]
    report(0.10, f"Read {n_pages} pages → {total} chunks. Starting embedding...")
    log(f"{n_pages} pages -> {total} chunks, {len(batches)} batches")

    # ---- fresh collection (wipe any half-built one)
    vs = Chroma(
        collection_name=collection,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )
    if vs._collection.count() > 0:
        try:
            vs.delete_collection()
        except Exception:
            pass
        vs = Chroma(
            collection_name=collection,
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings,
        )

    # ---- embed via NVIDIA API (progress + timeouts so it can never hang forever)
    def embed_batch(batch):
        texts = [c.page_content for c in batch]
        last_err = None
        for attempt in range(3):
            try:
                return embeddings.embed_documents(texts)
            except Exception as e:
                last_err = e
                time.sleep(3 * (attempt + 1))
        raise last_err

    ex = ThreadPoolExecutor(max_workers=EMBED_WORKERS)
    try:
        future_to_idx = {ex.submit(embed_batch, b): i for i, b in enumerate(batches)}
        done_count = 0
        for fut in as_completed(future_to_idx, timeout=EMBED_TOTAL_TIMEOUT):
            idx = future_to_idx[fut]
            vectors = fut.result(timeout=EMBED_BATCH_TIMEOUT)
            batch = batches[idx]
            start = idx * EMBED_BATCH
            # Chroma writes happen only in the main thread
            vs._collection.add(
                ids=[f"{collection}-{start + j}" for j in range(len(batch))],
                embeddings=[list(map(float, v)) for v in vectors],
                documents=[c.page_content for c in batch],
                metadatas=[
                    {"source": str(c.metadata.get("source", "document")),
                     "page": int(c.metadata["page"]) if isinstance(c.metadata.get("page"), int) else -1}
                    for c in batch
                ],
            )
            done_count += 1
            log(f"embedded batch {done_count}/{len(batches)}")
            report(0.10 + 0.90 * done_count / len(batches),
                   f"Embedding... batch {done_count}/{len(batches)}")
    except Exception as e:
        try:
            vs.delete_collection()
        except Exception:
            pass
        msg = f"{type(e).__name__}: {e}"
        if type(e).__name__ in ("TimeoutError",):
            msg = ("NVIDIA embedding API timed out. Check your API key, network, "
                   "or try again in a minute (rate limit).")
        return None, collection, {}, f"Processing failed: {msg}", warnings
    finally:
        # don't wait on hung threads
        ex.shutdown(wait=False, cancel_futures=True)

    stats = {"files": len(uploaded_files), "pages": n_pages, "words": n_words}
    with open(done_marker, "w") as fh:
        json.dump(stats, fh)

    return vs, collection, stats, None, warnings


def get_retriever(vs, k):
    return vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": max(FETCH_K, k), "lambda_mult": LAMBDA_MULT},
    )


def render_sources(sources):
    with st.expander("Sources used"):
        for s in sources:
            st.markdown(f"**{s['name']}** · page {s['page']}")
            st.caption(s["text"])


# ---------- state ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("vectorstore", None)
st.session_state.setdefault("active_doc", None)
st.session_state.setdefault("doc_names", [])
st.session_state.setdefault("stats", {"files": 0, "pages": 0, "words": 0})
st.session_state.setdefault("pending", None)

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("## 🎓 StudyBuddy AI")
    st.caption("Upload notes, textbooks or papers and chat with them.")

    st.markdown('<div class="section-title">Your material</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drop PDF or TXT files here",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    process = st.button("Process documents", type="primary",
                        use_container_width=True, disabled=not uploaded)

    depth = st.select_slider(
        "Answer depth",
        options=["Concise", "Balanced", "Detailed"],
        value="Balanced",
        help="Detailed answers pull from more of your material but can be a bit slower.",
    )
    k = DEPTH_TO_K[depth]

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- processing ----------
if process and uploaded:
    bar = st.sidebar.progress(0.0, text="Starting...")

    def update_progress(frac, text):
        bar.progress(min(max(frac, 0.0), 1.0), text=text)

    try:
        vs, collection, stats, err, warns = build_vectorstore(
            uploaded, progress=update_progress
        )
    except Exception as e:
        vs, collection, stats, warns = None, None, {}, []
        err = f"Unexpected error: {type(e).__name__}: {e}"
    bar.empty()

    for w in warns:
        st.sidebar.warning(w)

    if err:
        st.sidebar.error(err)
    else:
        if st.session_state.active_doc != collection:
            st.session_state.messages = []
        st.session_state.vectorstore = vs
        st.session_state.active_doc = collection
        st.session_state.doc_names = [f.name for f in uploaded]
        st.session_state.stats = {
            "files": stats.get("files", len(uploaded)),
            "pages": stats.get("pages", 0),
            "words": stats.get("words", 0),
        }
        st.sidebar.success("Ready. Start asking questions.")

# ---------- hero ----------
st.markdown(
    """
<div class="hero">
  <h1>🎓 StudyBuddy AI</h1>
  <p>Chat with your notes, textbooks and research papers. Get answers grounded in your own material.</p>
  <span class="badge">PDF &amp; TXT support</span>
  <span class="badge">Source citations</span>
  <span class="badge">Private to your session</span>
</div>
""",
    unsafe_allow_html=True,
)

# ---------- empty state ----------
if st.session_state.vectorstore is None:
    st.markdown('<div class="section-title">How it works</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    f1.markdown('<div class="feature"><div class="n">1</div><h4>Upload</h4><p>Add your PDF or TXT notes, books or papers from the sidebar.</p></div>', unsafe_allow_html=True)
    f2.markdown('<div class="feature"><div class="n">2</div><h4>Process</h4><p>Click <b>Process documents</b> to get your material ready.</p></div>', unsafe_allow_html=True)
    f3.markdown('<div class="feature"><div class="n">3</div><h4>Ask</h4><p>Get summaries, explanations and exam questions instantly.</p></div>', unsafe_allow_html=True)
    st.stop()

# ---------- stats ----------
s = st.session_state.stats
c1, c2, c3 = st.columns(3)
for col, num, lbl in [
    (c1, s["files"], "Files"),
    (c2, s["pages"], "Pages"),
    (c3, f"{s['words']:,}", "Words"),
]:
    col.markdown(f'<div class="stat-card"><div class="num">{num}</div><div class="lbl">{lbl}</div></div>',
                 unsafe_allow_html=True)
st.caption("Active: " + ", ".join(st.session_state.doc_names))

# ---------- quick study actions (horizontal row) ----------
st.markdown('<div class="section-title" style="margin-top:.8rem">Quick study actions</div>', unsafe_allow_html=True)
quick = {
    "📝 Summarize": "Give me a clear summary of this document.",
    "🔑 Key points": "List the key points and important concepts from this document.",
    "❓ Exam questions": "Give me 5 important exam questions with short answers based on this document.",
    "💡 Explain simply": "Explain the main topic of this document in very simple words with an example.",
}
qcols = st.columns(len(quick))
for col, (label, prompt_text) in zip(qcols, quick.items()):
    if col.button(label, use_container_width=True, key=f"quick_{label}"):
        st.session_state.pending = prompt_text

st.divider()

# ---------- chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

query = st.chat_input("Ask a question about your material...")
if st.session_state.pending:
    query = st.session_state.pending
    st.session_state.pending = None

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        retriever = get_retriever(st.session_state.vectorstore, k)
        with st.spinner("Searching your material..."):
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
                "page": (d.metadata["page"] + 1) if isinstance(d.metadata.get("page"), int) and d.metadata["page"] >= 0 else "-",
                "text": d.page_content[:400] + "...",
            }
            for d in docs
        ]
        render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
