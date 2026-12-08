import streamlit as st
import fitz  # PyMuPDF
from docx import Document
from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path

st.set_page_config(page_title="AI Semantic Document Search", page_icon="🔎", layout="wide")

@st.cache_resource
def load_model():
    # The first run downloads this model. Internet is required only for that first download.
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        pages = []
        with fitz.open(stream=data, filetype="pdf") as pdf:
            for page in pdf:
                pages.append(page.get_text())
        return "\n".join(pages)

    if name.endswith(".docx"):
        temp_path = Path("temp_uploaded.docx")
        temp_path.write_bytes(data)
        try:
            doc = Document(str(temp_path))
            return "\n".join(p.text for p in doc.paragraphs)
        finally:
            temp_path.unlink(missing_ok=True)

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")

    return ""

def split_into_chunks(text, chunk_size=180, overlap=40):
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap
    return chunks

st.title("🔎 AI Based Semantic Document Search")
st.write(
    "Upload PDF, DOCX, or TXT documents and search them using the meaning "
    "of your question, not only exact keyword matches."
)

with st.sidebar:
    st.header("About the project")
    st.write("This application extracts document text, divides it into small sections, "
             "converts sections into AI embeddings, and ranks sections by similarity to your query.")
    st.caption("Model: all-MiniLM-L6-v2")

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    with st.spinner("Reading documents and preparing text sections..."):
        all_chunks = []
        chunk_sources = []
        for file in uploaded_files:
            try:
                extracted = extract_text(file)
                chunks = split_into_chunks(extracted)
                for chunk in chunks:
                    all_chunks.append(chunk)
                    chunk_sources.append(file.name)
            except Exception as exc:
                st.warning(f"Could not read {file.name}: {exc}")

    if not all_chunks:
        st.error("No readable text was found. Check that the files contain selectable text.")
        st.stop()

    st.success(f"Loaded {len(uploaded_files)} file(s) and prepared {len(all_chunks)} text section(s).")

    query = st.text_input("Enter your search question", placeholder="Example: What are the objectives of this project?")
    top_k = st.slider("Number of results", min_value=1, max_value=min(10, len(all_chunks)), value=min(5, len(all_chunks)))

    if st.button("Search documents", type="primary", disabled=not query.strip()):
        try:
            with st.spinner("Understanding your question and searching..."):
                model = load_model()
                document_vectors = model.encode(
                    all_chunks, convert_to_numpy=True, normalize_embeddings=True,
                    show_progress_bar=False
                )
                query_vector = model.encode(
                    [query], convert_to_numpy=True, normalize_embeddings=True,
                    show_progress_bar=False
                )[0]
                scores = np.dot(document_vectors, query_vector)
                best_indices = np.argsort(scores)[::-1][:top_k]

            st.subheader("Search results")
            for rank, idx in enumerate(best_indices, start=1):
                with st.container(border=True):
                    st.markdown(f"**Result {rank} — {chunk_sources[idx]}**")
                    st.caption(f"Similarity score: {scores[idx]:.3f}")
                    st.write(all_chunks[idx])
        except Exception as exc:
            st.error(f"Search could not be completed: {exc}")
            st.info("Check your internet connection for the first model download, then try again.")
else:
    st.info("Upload at least one PDF, DOCX, or TXT file to begin.")

st.divider()
st.caption("Academic project prototype — AI Based Semantic Document Search")
