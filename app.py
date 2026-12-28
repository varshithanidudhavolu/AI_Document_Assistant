
import streamlit as st
import faiss
import requests
import numpy as np

from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Page configuration
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI & ML Document Assistant")
st.write("Ask questions from your PDF document.")

# PDF location
PDF_PATH = Path(__file__).parent / "data" / "AI & ML DIGITAL NOTES.pdf"

# Local AI model
OLLAMA_MODEL = "llama3.2:3b"

# Load embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# Read PDF
@st.cache_data
def read_pdf():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    reader = PdfReader(str(PDF_PATH))
    pages = []

    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)

    return pages

# Split text into chunks
def create_chunks(pages, chunk_size=500, overlap=100):
    chunks = []

    for page_number, text in enumerate(pages, start=1):
        words = text.split()

        for start in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[start:start + chunk_size])

            if chunk.strip():
                chunks.append({
                    "text": chunk,
                    "page": page_number
                })

    return chunks

# Create FAISS search index
@st.cache_resource
def create_vector_database():
    model = load_embedding_model()
    pages = read_pdf()
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No readable text found in the PDF.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, chunks

# Search relevant information
def search_documents(question, index, chunks, model):
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding, dtype="float32"
    )

    scores, indices = index.search(query_embedding, 4)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx != -1 and score > 0.15:
            results.append(chunks[idx])

    return results

# Generate answer using local Ollama
def generate_answer(question, results):
    context = "\n\n".join(
        [
            f"Page {item['page']}: {item['text']}"
            for item in results
        ]
    )

    prompt = f"""
    Answer the question using only the provided document context.

    If the answer is not available in the context,
    clearly say that the document does not contain the answer.

    DOCUMENT CONTEXT:
    {context}

    QUESTION:
    {question}
    """

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]

# Main application
try:
    with st.spinner("Loading PDF and AI models..."):
        index, chunks = create_vector_database()
        model = load_embedding_model()

    st.success("PDF processed successfully!")

    st.info(
        f"Total PDF pages: {len(read_pdf())} | "
        f"Text chunks: {len(chunks)}"
    )

    question = st.text_input(
        "Ask a question about your PDF:"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Searching and generating answer..."):

                results = search_documents(
                    question, index, chunks, model
                )

                if results:
                    answer = generate_answer(question, results)

                    st.subheader("Answer")
                    st.write(answer)

                    st.subheader("Source Pages")
                    for item in results:
                        st.write(f"Page {item['page']}")

                else:
                    st.warning(
                        "Relevant information was not found in the PDF."
                    )

        else:
            st.warning("Please enter a question.")

except requests.exceptions.ConnectionError:
    st.error(
        "Ollama is not running. Please install and start Ollama."
    )

except Exception as error:
    st.error(f"Error: {error}")
