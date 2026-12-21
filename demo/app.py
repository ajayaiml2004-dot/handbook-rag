import io
import os
import re

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from gtts import gTTS
from pypdf import PdfReader

st.set_page_config(page_title="Handbook Assistant", page_icon="📘")

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

DEFAULT_THRESHOLD = 0.68
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"
EMBED_BATCH_SIZE = 100
TOP_K = 2

LANGUAGES = {"English": "en", "Tamil": "ta", "Hindi": "hi"}

# Light styling only: a bit more breathing room and no footer
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 760px;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Gemini helpers
# ---------------------------------------------------------------------------
def embed(texts, task):
    """Embed texts in batches so large PDFs don't hit the API batch limit."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task),
        )
        vectors.extend(e.values for e in result.embeddings)
    return vectors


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


def transcribe(audio_bytes, mime="audio/wav"):
    """Speech -> text using Gemini."""
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=[
            "Transcribe this audio exactly in the language spoken. "
            "Return only the spoken text, nothing else.",
            types.Part.from_bytes(data=audio_bytes, mime_type=mime),
        ],
    )
    return (response.text or "").strip()


def speak(text, lang_code):
    """Text -> speech (MP3 bytes) using gTTS. Returns None if it fails."""
    clean = re.sub(r"[*_#`>]", "", text).strip()  # remove markdown symbols
    if not clean:
        return None
    try:
        buf = io.BytesIO()
        gTTS(text=clean, lang=lang_code).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None  # e.g. no internet; the text answer still shows


# ---------------------------------------------------------------------------
# PDF loading (cached so the same PDF is embedded only once)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading and embedding the PDF...")
def load_data(file_bytes):
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"

    chunks = chunk_by_section(text)
    if len(chunks) < 3:
        chunks = chunk_fixed(text)

    vectors = embed(chunks, "RETRIEVAL_DOCUMENT")
    return chunks, vectors


# ---------------------------------------------------------------------------
# Retrieval + answering
# ---------------------------------------------------------------------------
def ask(question, chunks, chunk_matrix, threshold, speak_on, lang_code):
    q_vec = np.array(embed([question], "RETRIEVAL_QUERY")[0])
    q_vec = q_vec / np.linalg.norm(q_vec)

    sims = chunk_matrix @ q_vec  # cosine similarity (vectors are normalised)
    top_idx = np.argsort(sims)[::-1][:TOP_K]
    best_score = float(sims[top_idx[0]])

    if best_score < threshold:
        answer = "This is not covered in the document."
    else:
        context = "\n\n".join(chunks[i] for i in top_idx)
        answer = generate_answer(question, context)

    audio_out = None
    if speak_on:
        with st.spinner("Preparing voice answer..."):
            audio_out = speak(answer, lang_code)

    st.session_state.history.append((question, answer, best_score, audio_out))
    st.session_state.just_answered = True  # autoplay only this new answer


def clear_all():
    st.session_state.history = []
    st.session_state.q_input = ""
    st.session_state.last_q = None


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("📘 Handbook Assistant")
st.caption("Ask questions about your PDF by typing or speaking. Answers come only from the document.")

st.sidebar.header("⚙️ Settings")
threshold = st.sidebar.slider(
    "Similarity threshold", 0.0, 1.0, DEFAULT_THRESHOLD, 0.01,
    help="Below this score the app answers 'not covered'.",
)
speak_on = st.sidebar.toggle("🔊 Speak answers aloud", value=True)
lang_name = st.sidebar.selectbox(
    "Answer voice language", list(LANGUAGES.keys()),
    help="Pick the language the answer is written in.",
)
lang_code = LANGUAGES[lang_name]

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is None:
    st.info("Upload a PDF to begin.")
    st.stop()

chunks, chunk_vectors = load_data(uploaded.getvalue())
st.success(f"✅ Document ready ({len(chunks)} sections loaded)")

# Normalise once so similarity is a fast matrix multiply
chunk_matrix = np.array(chunk_vectors)
chunk_matrix = chunk_matrix / np.linalg.norm(chunk_matrix, axis=1, keepdims=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "last_audio" not in st.session_state:
    st.session_state.last_audio = None
if "last_q" not in st.session_state:
    st.session_state.last_q = None
if "just_answered" not in st.session_state:
    st.session_state.just_answered = False

st.divider()

# Text input
question = st.text_input(
    "Ask a question about the handbook",
    key="q_input",
    placeholder="e.g. What is the leave policy?",
)
if question and question != st.session_state.last_q:
    st.session_state.last_q = question
    ask(question, chunks, chunk_matrix, threshold, speak_on, lang_code)

# Voice input
audio = st.audio_input("Or ask with your voice 🎤")
if audio is not None:
    audio_bytes = audio.getvalue()
    if audio_bytes != st.session_state.last_audio:  # avoid re-processing on rerun
        st.session_state.last_audio = audio_bytes
        with st.spinner("Listening..."):
            spoken_text = transcribe(audio_bytes)
        if spoken_text:
            st.info(f"🗣️ You said: {spoken_text}")
            ask(spoken_text, chunks, chunk_matrix, threshold, speak_on, lang_code)
        else:
            st.warning("Couldn't catch that. Please try again.")

st.button("🗑️ Clear history", on_click=clear_all)

if st.session_state.history:
    st.subheader("Conversation")

for n, (q, a, s, voice) in enumerate(reversed(st.session_state.history)):
    with st.container(border=True):
        st.markdown(f"**💬 {q}**")
        st.write(a)
        if voice:
            # n == 0 is the newest answer; autoplay it only in the run that created it
            st.audio(voice, format="audio/mp3",
                     autoplay=(n == 0 and st.session_state.just_answered))
        st.caption(f"Best score: {s:.3f}")

st.session_state.just_answered = False