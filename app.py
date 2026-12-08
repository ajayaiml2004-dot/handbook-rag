import os
import json
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
import re

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

THRESHOLD = 0.68
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"


def read_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text


def chunk_by_section(text):
    parts = re.split(r"\n(?=\d+\.\s)", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_fixed(text, size=800, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed(texts, task):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task),
    )
    return [e.values for e in result.embeddings]


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def generate_answer(question, context):
    prompt = f"""Answer the question using ONLY the context below.
Give a direct, short answer.
Do NOT say "not covered" if the context contains the answer.
Only if the context has no answer, say what related information it contains
and state that this exact case is not covered.

Context:
{context}

Question: {question}
"""
    response = client.models.generate_content(model=GEN_MODEL, contents=prompt)
    return response.text


@st.cache_resource
def load_data(file_bytes):
    import io
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    chunks = chunk_by_section(text)
    if len(chunks)< 3:
        chunks = chunk_fixed(text)
    vectors = embed(chunks, "RETRIEVAL_DOCUMENT")
    return chunks, vectors

def clear_all():
    st.session_state.history = []
    st.session_state.q_input = ""

st.title("Handbook Assistant")
uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is None:
    st.info("Upload a PDF to begin.")
    st.stop()

chunks, chunk_vectors = load_data(uploaded.getvalue())


if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask a question about the handbook",key="q_input")


if question:
    q_vec = embed([question], "RETRIEVAL_QUERY")[0]
    scores = [(cosine_similarity(q_vec, v), i) for i, v in enumerate(chunk_vectors)]
    top = sorted(scores, reverse=True)[:2]
    best_score = top[0][0]

    if best_score < THRESHOLD:
        answer = "This is not covered in the document."
    else:
        context = "\n\n".join(chunks[i] for _, i in top)
        answer = generate_answer(question, context)

    st.session_state.history.append((question, answer, best_score))

st.button("Clear history", on_click=clear_all)

for q, a, s in reversed(st.session_state.history):
    st.markdown(f"**Q:** {q}")
    st.write(a)
    st.caption(f"Best score: {s:.3f}")
    st.divider()