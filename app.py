import io

import faiss
import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


st.set_page_config(page_title="DocuMind — Grounded Document Q&A", page_icon="📚", layout="wide")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def split_text_with_overlap(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def extract_chunks(uploaded_files):
    all_chunks = []
    empty_files = []

    for uploaded_file in uploaded_files:
        try:
            reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
            file_had_text = False
            for page_number, page in enumerate(reader.pages, start=1):
                try:
                    page_text = page.extract_text() or ""
                except Exception:
                    page_text = ""

                if page_text.strip():
                    file_had_text = True
                    for chunk in split_text_with_overlap(page_text):
                        all_chunks.append({
                            "text": chunk,
                            "filename": uploaded_file.name,
                            "page": page_number,
                        })

            if not file_had_text:
                empty_files.append(uploaded_file.name)
        except Exception as exc:
            empty_files.append(f"{uploaded_file.name} (could not read: {exc})")

    return all_chunks, empty_files


def build_faiss_index(chunks):
    model = get_embedding_model()
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def get_adaptive_top_k():
    chunk_count = len(st.session_state.document_chunks)
    if chunk_count == 0:
        return 4

    # Increase retrieval depth as the corpus grows, while keeping API context bounded.
    return min(16, max(4, 4 + (chunk_count - 1) // 250))


def retrieve(query, top_k):
    if st.session_state.faiss_index is None:
        return []

    model = get_embedding_model()
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    scores, indices = st.session_state.faiss_index.search(query_embedding, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        result = dict(st.session_state.document_chunks[idx])
        result["score"] = float(score)
        results.append(result)
    return results


def get_gemini_api_key():
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
        return api_key.strip() if api_key else None
    except Exception:
        return None


def generate_answer(api_key, question, retrieved_chunks):
    context = "\n\n".join(
        f"Source: {item['filename']}, p. {item['page']}\nContent: {item['text']}"
        for item in retrieved_chunks
    )

    system_instruction = (
        "You are a grounded document Q&A assistant. Answer ONLY from the provided context. "
        "Do not use outside knowledge. If the answer is not supported by the context, say exactly: "
        "'The provided documents do not contain enough information to answer this question.' "
        "Cite every factual claim inline using the format (filename.pdf, p. X). Use only sources in the context."
    )

    prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )
    return response.text


if "messages" not in st.session_state:
    st.session_state.messages = []
if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = []
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


st.title("📚 DocuMind — Grounded Document Q&A")
st.caption("Upload PDFs, build a local semantic index, and ask grounded questions with source citations.")

api_key = get_gemini_api_key()

with st.sidebar:
    st.header("Configuration")
    uploaded_files = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)

    process_clicked = st.button("Process & Index PDFs", width="stretch")

    if not api_key:
        st.error("Gemini API key is not configured. Add GEMINI_API_KEY to Streamlit Secrets.")

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Extracting PDF text and building embeddings..."):
                chunks, empty_files = extract_chunks(uploaded_files)

            if empty_files:
                st.warning("No readable text found in: " + ", ".join(empty_files))

            if not chunks:
                st.error("No usable text could be extracted. The index was not created.")
                st.session_state.document_chunks = []
                st.session_state.faiss_index = None
                st.session_state.indexed_files = []
            else:
                try:
                    st.session_state.document_chunks = chunks
                    st.session_state.faiss_index = build_faiss_index(chunks)
                    st.session_state.indexed_files = sorted({item["filename"] for item in chunks})
                    st.success("Processed")
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

    if st.session_state.indexed_files:
        st.markdown("**Indexed documents**")
        for filename in st.session_state.indexed_files:
            st.write(f"• {filename}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "retrieved" in message:
            with st.expander("View Retrieved Context"):
                for position, item in enumerate(message["retrieved"], start=1):
                    st.markdown(f"**{position}. {item['filename']} — p. {item['page']}**")
                    st.caption(f"Similarity score: {item['score']:.4f}")
                    st.write(item["text"])

prompt = st.chat_input("Ask a question about your PDFs")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.faiss_index is None:
            answer = "Please upload and process PDF documents before asking a question."
            retrieved = []
            st.markdown(answer)
        elif not api_key:
            answer = "The app is not configured with a Gemini API key. Please contact the app administrator."
            retrieved = []
            st.markdown(answer)
        else:
            with st.spinner("Searching documents and generating an answer..."):
                try:
                    retrieved = retrieve(prompt, get_adaptive_top_k())
                    if not retrieved:
                        answer = "The provided documents do not contain enough information to answer this question."
                    else:
                        answer = generate_answer(api_key, prompt, retrieved)
                except Exception as exc:
                    error_text = str(exc).lower()
                    if "401" in error_text or "unauthenticated" in error_text or "api key not valid" in error_text:
                        answer = "Gemini authentication failed. The app administrator needs to replace GEMINI_API_KEY in Streamlit Secrets."
                    else:
                        answer = "Sorry, the answer could not be generated because Gemini or document processing encountered an error."
                    retrieved = []

            st.markdown(answer)
            if retrieved:
                with st.expander("View Retrieved Context"):
                    for position, item in enumerate(retrieved, start=1):
                        st.markdown(f"**{position}. {item['filename']} — p. {item['page']}**")
                        st.caption(f"Similarity score: {item['score']:.4f}")
                        st.write(item["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "retrieved": retrieved,
    })
