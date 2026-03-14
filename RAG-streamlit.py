import re
import string
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import streamlit as st
import PyPDF2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from google import genai


# =========================================================
# 1) SET API KEY DI SINI (sesuai permintaan: set di Python)
# =========================================================
API_KEY = "AIzaSyAR9KW1O9kT8hJxk6aLg4vbCzti6XVExPM"

# =========================================================
# 2) MODEL FALLBACK (karena nama model bisa beda-beda)
# =========================================================
EMBED_MODEL_CANDIDATES = [
    "text-embedding-004",
    # fallback (kalau akun kamu beda/versi beda):
    "embedding-001",
]

GEN_MODEL_CANDIDATES = [
    # coba beberapa yang umum/sering tersedia
    "gemini-1.5-flash",
    "gemini-2.0-flash",
    "gemini-3-flash-preview",
    "gemini-1.5-pro",
]


# =========================
# Text utils
# =========================
def normalize_text(s: str) -> str:
    s = s or ""
    s = s.replace("\x00", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def preprocess_text(text: str) -> str:
    text = (text or "").lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    overlap = max(0, min(overlap, chunk_size - 1))
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        ch = text[start:end].strip()
        if ch:
            chunks.append(ch)
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


# =========================
# PDF reading (per page)
# =========================
def extract_pdf_pages(uploaded_file) -> List[Tuple[int, str]]:
    """
    Returns list of (page_number_1based, page_text)
    """
    reader = PyPDF2.PdfReader(uploaded_file)
    pages: List[Tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        t = page.extract_text() or ""
        t = normalize_text(t)
        if t:
            pages.append((i, t))
    return pages


# =========================
# Data structures
# =========================
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    preprocessed: str


# =========================
# TF-IDF retriever
# =========================
class TFIDFRetriever:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.texts = [c.preprocessed for c in chunks]
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(self.texts) if self.texts else None

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.texts or self.matrix is None:
            return []
        q = preprocess_text(query)
        qv = self.vectorizer.transform([q])
        sims = cosine_similarity(qv, self.matrix).flatten()
        top_k = max(1, min(top_k, len(self.chunks)))
        idxs = sims.argsort()[-top_k:][::-1]
        results = []
        for rank, idx in enumerate(idxs):
            c = self.chunks[idx]
            results.append({
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "source": c.source,
                "text": c.text,
                "score": float(sims[idx]),
                "rank": rank + 1,
            })
        return results


# =========================
# Gemini embedding retriever
# =========================
class GeminiEmbeddingRetriever:
    def __init__(self, chunks: List[Chunk], client: genai.Client, embed_model: str):
        self.chunks = chunks
        self.client = client
        self.embed_model = embed_model
        self.texts = [c.text for c in chunks]
        self.embeddings = self._embed_all_chunks()

    def _embed_one(self, text: str) -> np.ndarray:
        resp = self.client.models.embed_content(model=self.embed_model, contents=text)

        # Robust parsing across SDK versions
        values = None

        # 1) Newer/official API shape: resp.embedding.values
        if hasattr(resp, "embedding") and resp.embedding is not None:
            emb = resp.embedding
            if hasattr(emb, "values"):
                values = emb.values
            elif isinstance(emb, dict) and "values" in emb:
                values = emb["values"]

        # 2) Some SDK wrappers expose resp.embeddings (list)
        if values is None and hasattr(resp, "embeddings") and resp.embeddings:
            first = resp.embeddings[0]
            if hasattr(first, "values"):
                values = first.values
            elif isinstance(first, dict) and "values" in first:
                values = first["values"]
            elif isinstance(first, (list, tuple)):
                values = first  # already a vector

        if values is None:
            raise RuntimeError(f"Unrecognized embed_content response shape: {type(resp)} | {resp}")

        return np.array(values, dtype=np.float32)

    def _embed_all_chunks(self) -> np.ndarray:
        if not self.texts:
            return np.zeros((0, 1), dtype=np.float32)

        embs = []
        for t in self.texts:
            embs.append(self._embed_one(t))
        return np.vstack(embs)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if len(self.texts) == 0:
            return []
        q_emb = self._embed_one(query)
        sims = cosine_similarity([q_emb], self.embeddings).flatten()
        top_k = max(1, min(top_k, len(self.chunks)))
        idxs = sims.argsort()[-top_k:][::-1]
        results = []
        for rank, idx in enumerate(idxs):
            c = self.chunks[idx]
            results.append({
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "source": c.source,
                "text": c.text,
                "score": float(sims[idx]),
                "rank": rank + 1,
            })
        return results


# =========================
# RRF Fusion
# score(d) = sum_i 1/(k + rank_i(d))
# =========================
class RAGFusionRetriever:
    def __init__(self, k: int = 60):
        self.k = k

    def fuse(self,
             tfidf_results: List[Dict[str, Any]],
             embed_results: List[Dict[str, Any]],
             top_k: int = 5) -> List[Dict[str, Any]]:
        scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}

        for r in tfidf_results:
            cid = r["chunk_id"]
            chunk_map[cid] = r
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.k + r["rank"])

        for r in embed_results:
            cid = r["chunk_id"]
            chunk_map[cid] = r
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.k + r["rank"])

        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for cid, sc in fused:
            item = dict(chunk_map[cid])
            item["rrf_score"] = float(sc)
            results.append(item)
        return results


# =========================
# Gemini response generator
# =========================
class GeminiResponseGenerator:
    def __init__(self, client: genai.Client, gen_model: str, max_context_chars: int = 7000):
        self.client = client
        self.gen_model = gen_model
        self.max_context_chars = max_context_chars

    def generate(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        total = 0
        parts = []
        for c in contexts:
            block = f"Source: {c['source']}\n{c['text']}\n"
            if total + len(block) > self.max_context_chars:
                break
            parts.append(block)
            total += len(block)

        context_text = "\n\n".join(parts).strip()

        prompt = (
            f"{context_text}\n\n"
            "Answer the question STRICTLY using only the sources above.\n"
            "If the answer is not in the sources, say you cannot find it.\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

        resp = self.client.models.generate_content(model=self.gen_model, contents=prompt)
        return (resp.text or "").strip()


# =========================
# Pipeline
# =========================
@dataclass
class Pipeline:
    chunks: List[Chunk]
    tfidf: TFIDFRetriever
    embed: GeminiEmbeddingRetriever
    fusion: RAGFusionRetriever
    gen: GeminiResponseGenerator
    embed_model: str
    gen_model: str


def pick_first_working_embed_model(client: genai.Client) -> str:
    last_err = None
    for m in EMBED_MODEL_CANDIDATES:
        try:
            _ = client.models.embed_content(model=m, contents="test")
            return m
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Tidak ada embedding model yang cocok dari list candidate. Error terakhir: {last_err}")


def pick_first_working_gen_model(client: genai.Client) -> str:
    last_err = None
    for m in GEN_MODEL_CANDIDATES:
        try:
            _ = client.models.generate_content(model=m, contents="test")
            return m
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Tidak ada generate model yang cocok dari list candidate. Error terakhir: {last_err}")


def build_chunks_from_pdfs(files, chunk_size: int, overlap: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    for doc_i, f in enumerate(files, start=1):
        doc_id = f"doc_{doc_i}:{f.name}"
        pages = extract_pdf_pages(f)

        if not pages:
            continue

        for (page_no, page_text) in pages:
            for ci, ch in enumerate(chunk_text(page_text, chunk_size=chunk_size, overlap=overlap), start=1):
                chunk_id = f"{doc_id}|p{page_no}|c{ci}"
                source = f"{f.name} — p.{page_no} — chunk {ci}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        source=source,
                        text=ch,
                        preprocessed=preprocess_text(ch),
                    )
                )
    return chunks


def build_pipeline(files, client: genai.Client, chunk_size: int, overlap: int) -> Pipeline:
    chunks = build_chunks_from_pdfs(files, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise RuntimeError("Tidak ada teks yang berhasil diekstrak dari PDF (kemungkinan PDF scan / gambar).")

    embed_model = pick_first_working_embed_model(client)
    gen_model = pick_first_working_gen_model(client)

    tfidf = TFIDFRetriever(chunks)
    embed = GeminiEmbeddingRetriever(chunks, client=client, embed_model=embed_model)
    fusion = RAGFusionRetriever(k=60)
    gen = GeminiResponseGenerator(client=client, gen_model=gen_model)

    return Pipeline(chunks=chunks, tfidf=tfidf, embed=embed, fusion=fusion, gen=gen,
                    embed_model=embed_model, gen_model=gen_model)


def answer_query(p: Pipeline, query: str, top_k: int, tfidf_k: int, embed_k: int) -> Tuple[str, List[str], List[str]]:
    tfidf_res = p.tfidf.retrieve(query, top_k=tfidf_k)
    emb_res = p.embed.retrieve(query, top_k=embed_k)
    fused = p.fusion.fuse(tfidf_res, emb_res, top_k=top_k)

    answer = p.gen.generate(query, fused)
    sources = [x["source"] for x in fused]
    contexts = [x["text"] for x in fused]
    return answer, sources, contexts


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="RAG Fusion (Gemini) — PDF", layout="wide")
st.title("RAG Fusion (Gemini) — PDF")
st.caption("TF-IDF + Gemini Embedding + RRF Fusion + Gemini Generate (chunked per page).")

if not API_KEY or API_KEY.strip() in ("", "xxx", "PASTE_API_KEY_GEMINI_KAMU_DI_SINI"):
    st.error("API_KEY belum diisi. Isi variabel API_KEY di file ini dulu.")
    st.stop()

# Init client once
if "genai_client" not in st.session_state:
    st.session_state.genai_client = genai.Client(api_key=API_KEY)

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.header("📄 Upload PDF")
    files = st.file_uploader("Upload 1+ PDF (text-based)", type=["pdf"], accept_multiple_files=True)

    st.divider()
    st.header("⚙️ Index Settings")
    chunk_size = st.slider("Chunk size (chars)", 400, 2000, 1100, step=50)
    overlap = st.slider("Overlap (chars)", 0, 500, 200, step=10)

    st.divider()
    st.header("🔎 Retrieval Settings")
    top_k = st.slider("Final contexts (top_k)", 1, 8, 4)
    tfidf_k = st.slider("TF-IDF candidates", 1, 20, 8)
    embed_k = st.slider("Embedding candidates", 1, 20, 8)
    show_context = st.toggle("Show retrieved context", value=False)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        build = st.button("Build / Update Index", type="primary")
    with col2:
        if st.button("🧹 Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    if build:
        if not files:
            st.warning("Upload minimal 1 PDF dulu.")
        else:
            try:
                with st.spinner("Building index (embedding per-chunk bisa agak lama)..."):
                    p = build_pipeline(
                        files=files,
                        client=st.session_state.genai_client,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                st.session_state.pipeline = p
                st.success(f"Index siap. Total chunks: {len(p.chunks)}")
                st.info(f"Embedding model: {p.embed_model}\n\nGenerate model: {p.gen_model}")
            except Exception as e:
                st.error(f"Gagal build index: {e}")

    st.divider()
    if st.button("🔍 List Models (debug)"):
        try:
            # Ini buat debug kalau model 404 lagi
            models = list(st.session_state.genai_client.models.list())
            st.write(f"Total models: {len(models)}")
            for m in models[:60]:
                st.write(getattr(m, "name", str(m)))
            if len(models) > 60:
                st.write("... (dipotong, terlalu banyak)")
        except Exception as e:
            st.error(f"Gagal list models: {e}")


# Render chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"- {s}")
        if show_context and m.get("contexts"):
            with st.expander("Retrieved Context"):
                for i, c in enumerate(m["contexts"], start=1):
                    st.markdown(f"**Chunk {i}**")
                    st.write(c)
                    st.divider()


# Chat input
q = st.chat_input("Tanya sesuatu berdasarkan PDF...")
if q:
    st.session_state.messages.append({"role": "user", "content": q})

    with st.chat_message("assistant"):
        if st.session_state.pipeline is None:
            st.warning("Index belum dibuat. Upload PDF lalu klik **Build / Update Index** dulu.")
            st.session_state.messages.append({"role": "assistant", "content": "Index belum dibuat.", "sources": []})
        else:
            with st.spinner("Retrieving + generating..."):
                ans, sources, contexts = answer_query(
                    st.session_state.pipeline,
                    q,
                    top_k=top_k,
                    tfidf_k=tfidf_k,
                    embed_k=embed_k,
                )

            st.markdown(ans if ans else "(Tidak ada jawaban dari model.)")
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"- {s}")
            if show_context and contexts:
                with st.expander("Retrieved Context"):
                    for i, c in enumerate(contexts, start=1):
                        st.markdown(f"**Chunk {i}**")
                        st.write(c)
                        st.divider()

            st.session_state.messages.append(
                {"role": "assistant", "content": ans, "sources": sources, "contexts": contexts}
            )
