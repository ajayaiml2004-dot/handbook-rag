import io
import os
import re
import tempfile
import time

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from gtts import gTTS
from langchain_community.document_loaders import PyPDFLoader          # NEW: loader
from langchain_core.chat_history import InMemoryChatMessageHistory     # NEW: memory store
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda                    # NEW: python fn -> chain step
from langchain_core.runnables.history import RunnableWithMessageHistory  # NEW: auto memory
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LangChain v1 moved these "classic" chains into a separate package:
#   pip install langchain-classic
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

st.set_page_config(page_title="Handbook Assistant", page_icon="📘")

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

DEFAULT_THRESHOLD = 0.6
EMBED_MODEL = "models/gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"
TOP_K = 2
MEMORY_TURNS = 3
NOT_COVERED = "This is not covered in the document."

LANGUAGES = {"English": "en", "Tamil": "ta", "Hindi": "hi"}

embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=API_KEY)
llm = ChatGoogleGenerativeAI(model=GEN_MODEL, google_api_key=API_KEY)
client = genai.Client(api_key=API_KEY)  # raw SDK, only for speech-to-text

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
# Used by create_history_aware_retriever. It MUST have {input} + a chat_history slot.
contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You rewrite questions. Using the chat history, rewrite the user's latest "
     "question so it can be understood WITHOUT the history. Replace words like "
     "'it', 'that', 'they' with what they refer to. "
     "If the question is already complete, return it unchanged. "
     "Do NOT answer the question. Output ONLY the rewritten question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Used by create_stuff_documents_chain. It MUST have {context}.
qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below.\n"
     "Give a direct, short answer.\n"
     'Do NOT say "not covered" if the context contains the answer.\n'
     "Only if the context has no answer, say what related information it contains "
     "and state that this exact case is not covered.\n\n"
     "Context:\n{context}"),
    ("human", "{input}"),
])

# NEW: Decider. Is this just small talk, or a real question?
router_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Decide what kind of message this is. Reply with ONE word only.\n"
     "CHAT = greetings, thanks, goodbye, or small talk (hi, thanks, how are you).\n"
     "ASK = anything else, including questions and follow-up questions."),
    ("human", "{input}"),
])

# NEW: Used to reply to small talk
chat_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a friendly Handbook Assistant. Reply to the message in one short "
     "sentence, and mention that you can answer questions about the uploaded PDF."),
    ("human", "{input}"),
])

router_chain = router_prompt | llm
chat_chain = chat_prompt | llm

st.markdown(
    "<style>.block-container {padding-top: 2rem; max-width: 760px;} "
    "footer {visibility: hidden;}</style>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
TRANSIENT_HINTS = ("500", "502", "503", "504", "429", "INTERNAL", "UNAVAILABLE",
                   "RESOURCE_EXHAUSTED", "OVERLOADED", "DEADLINE", "TIMEOUT", "TIMED OUT")


def is_transient(err):
    """True for temporary server-side problems worth retrying (not bad API keys etc.)."""
    return any(h in str(err).upper() for h in TRANSIENT_HINTS)


def with_retry(fn, tries=5, wait=3, label="Gemini API"):
    """Run fn(). On a temporary error, wait and try again.
    Waits grow each time: 3s, 6s, 12s, 24s (capped at 30s).
    Permanent errors (wrong key, bad request) are raised straight away."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == tries or not is_transient(e):
                raise
            delay = min(wait * 2 ** (attempt - 1), 30)
            st.toast(f"⚠️ {label} busy (try {attempt}/{tries}). Retrying in {delay}s...")
            time.sleep(delay)


def transcribe(audio_bytes, mime="audio/wav"):
    response = with_retry(lambda: client.models.generate_content(
        model=GEN_MODEL,
        contents=[
            "Transcribe this audio exactly in the language spoken. "
            "Return only the spoken text, nothing else.",
            types.Part.from_bytes(data=audio_bytes, mime_type=mime),
        ],
    ), label="Speech-to-text")
    return (response.text or "").strip()


def speak(text, lang_code):
    clean = re.sub(r"[*_#`>]", "", text).strip()
    if not clean:
        return None
    try:
        buf = io.BytesIO()
        gTTS(text=clean, lang=lang_code).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


def get_text(message):
    """NEW: return only the text from a Gemini reply (it may be a list of blocks)."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


def is_chitchat(question):
    """NEW: ask Gemini 'CHAT or ASK?'. True means small talk (no PDF search needed)."""
    try:
        result = with_retry(lambda: router_chain.invoke({"input": question}), label="Router")
        return "CHAT" in get_text(result).upper()
    except Exception:
        return False  # if the decider fails, search the PDF like before


# ---------------------------------------------------------------------------
# 1) DOCUMENT LOADER: PDF -> Documents -> chunks -> vector store
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Reading and embedding the PDF...")
def build_vectorstore(file_bytes):
    # PyPDFLoader wants a file PATH, so write the upload to a temp file first
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        pages = PyPDFLoader(tmp_path).load()  # one Document per page
    finally:
        os.remove(tmp_path)

    for p in pages:  # loader pages start at 0, humans count from 1
        p.metadata["page"] = int(p.metadata.get("page", 0)) + 1

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    docs = [d for d in splitter.split_documents(pages) if d.page_content.strip()]

    store = with_retry(lambda: InMemoryVectorStore.from_documents(docs, embeddings))
    return store, len(docs), len(pages)


# ---------------------------------------------------------------------------
# 2) RETRIEVER + 3) STUFF CHAIN + 4) RETRIEVAL CHAIN + 5) HISTORY-AWARE RETRIEVER
#    + 6) RunnableWithMessageHistory
# ---------------------------------------------------------------------------
def make_retriever(store, threshold):
    """A retriever = a Runnable: query string in -> list[Document] out.

    Plain version would be:  store.as_retriever(search_kwargs={"k": TOP_K})
    but that hides scores, and we need them for the threshold gate, so we
    wrap similarity_search_with_score in a RunnableLambda.
    """
    def _retrieve(query: str):
        if not query or not query.strip():
            return []
        results = store.similarity_search_with_score(query, k=TOP_K)
        # remember the best score (even if rejected) so the UI can show it
        st.session_state.last_best = float(results[0][1]) if results else 0.0
        kept = []
        for doc, score in results:
            if score >= threshold:
                doc.metadata["score"] = float(score)
                kept.append(doc)
        return kept

    return RunnableLambda(_retrieve)


def build_rag_chain(store, threshold):
    # (5) history-aware retriever: rewrite follow-up -> then search.
    #     If chat_history is empty it skips the rewrite (no LLM call).
    retriever = create_history_aware_retriever(
        llm, make_retriever(store, threshold), contextualize_prompt
    )

    # (3) stuff chain: "stuff" all retrieved docs into {context}, call the LLM
    stuff_chain = create_stuff_documents_chain(llm, qa_prompt)

    # Gate: nothing passed the threshold -> skip the LLM, answer directly
    gated_answer = RunnableLambda(
        lambda x: NOT_COVERED if not x["context"] else stuff_chain.invoke(x)
    )

    # (4) retrieval chain: retriever + answer chain joined.
    #     Output dict: {"input", "chat_history", "context", "answer"}
    return create_retrieval_chain(retriever, gated_answer)


def get_memory():
    if "chat_memory" not in st.session_state:
        st.session_state.chat_memory = InMemoryChatMessageHistory()
    return st.session_state.chat_memory


def ask(question, store, threshold, speak_on, lang_code):
    memory = get_memory()
    memory.messages = memory.messages[-2 * MEMORY_TURNS:]  # keep last 3 Q&A pairs

    # NEW: small talk ("hi", "thanks") gets a friendly reply, with no PDF search
    if is_chitchat(question):
        try:
            reply = with_retry(lambda: chat_chain.invoke({"input": question}), label="Gemini")
        except Exception:
            st.session_state.last_q = None
            st.error("❌ Gemini API is not responding right now. Please try again in a minute.")
            return
        answer = get_text(reply)
        audio_out = speak(answer, lang_code) if speak_on else None
        st.session_state.history.append((question, answer, None, audio_out, []))
        st.session_state.just_answered = True
        return

    rag_chain = build_rag_chain(store, threshold)
    # (6) wraps the chain: loads history in, saves the new Q&A after each call
    chain_with_memory = RunnableWithMessageHistory(
        rag_chain,
        lambda _: memory,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    try:
        result = with_retry(lambda: chain_with_memory.invoke(
            {"input": question},
            config={"configurable": {"session_id": "default"}},
        ), tries=5, wait=3, label="Gemini")
    except Exception as e:
        st.session_state.last_q = None  # lets the same question be sent again
        st.error("❌ Gemini API is not responding right now. Please try again in a minute.")
        st.caption(f"Details: {str(e)[:200]}")
        return

    answer = str(result["answer"])
    docs = result["context"]
    pages = sorted({d.metadata["page"] for d in docs})
    best_score = st.session_state.get("last_best", 0.0)

    audio_out = None
    if speak_on:
        with st.spinner("Preparing voice answer..."):
            audio_out = speak(answer, lang_code)

    st.session_state.history.append((question, answer, best_score, audio_out, pages))
    st.session_state.just_answered = True


def clear_all():
    st.session_state.history = []
    st.session_state.chat_memory = InMemoryChatMessageHistory()
    st.session_state.q_input = ""
    st.session_state.last_q = None


# ---------------------------------------------------------------------------
# UI (same as before, minus the "Searched as" line)
# ---------------------------------------------------------------------------
st.title("📘 Handbook Assistant")
st.caption("Ask questions about your PDF by typing or speaking. Follow-up questions work too.")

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

store, n_chunks, n_pages = build_vectorstore(uploaded.getvalue())
st.success(f"✅ Document ready ({n_pages} pages, {n_chunks} chunks loaded)")

for key, default in [("history", []), ("last_audio", None), ("last_q", None),
                     ("just_answered", False), ("last_best", 0.0)]:
    if key not in st.session_state:
        st.session_state[key] = default

st.divider()

question = st.text_input(
    "Ask a question about the handbook", key="q_input",
    placeholder="e.g. What is the leave policy?",
)
if question and question != st.session_state.last_q:
    st.session_state.last_q = question
    with st.spinner("Thinking..."):
        ask(question, store, threshold, speak_on, lang_code)

audio = st.audio_input("Or ask with your voice 🎤")
if audio is not None:
    audio_bytes = audio.getvalue()
    if audio_bytes != st.session_state.last_audio:
        st.session_state.last_audio = audio_bytes
        with st.spinner("Listening..."):
            try:
                spoken_text = transcribe(audio_bytes)
            except Exception:
                spoken_text = ""
                st.error("❌ Speech-to-text failed. Please try again.")
        if spoken_text:
            st.info(f"🗣️ You said: {spoken_text}")
            with st.spinner("Thinking..."):
                ask(spoken_text, store, threshold, speak_on, lang_code)
        else:
            st.warning("Couldn't catch that. Please try again.")

st.button("🗑️ Clear history", on_click=clear_all)

if st.session_state.history:
    st.subheader("Conversation")

for n, (q, a, s, voice, pages) in enumerate(reversed(st.session_state.history)):
    with st.container(border=True):
        st.markdown(f"**💬 {q}**")
        st.write(a)
        if voice:
            st.audio(voice, format="audio/mp3",
                     autoplay=(n == 0 and st.session_state.just_answered))
        # NEW: chat replies have no score, so show a different caption for them
        caption = f"Best score: {s:.3f}" if s is not None else "💬 Chat reply (PDF not searched)"
        if pages:
            caption += " · 📄 Pages: " + ", ".join(str(p) for p in pages)
        st.caption(caption)

st.session_state.just_answered = False