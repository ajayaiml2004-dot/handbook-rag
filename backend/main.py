"""Handbook Assistant - FastAPI backend.

Same RAG logic as the Streamlit app, but with no Streamlit inside.
React (or any other UI) talks to it over HTTP.

Answers and embeddings run locally with Ollama.
Only speech-to-text still uses Gemini.

Run:  uvicorn main:app --reload
Test: open http://127.0.0.1:8000/docs
"""
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import time
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from google import genai
from google.genai import types
from gtts import gTTS
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("handbook")

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")  # only needed for speech-to-text
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing. Put it in backend/.env")

DEFAULT_THRESHOLD = 0.68
MIN_SCORE = 0.0  # testing: used instead of the threshold sent by the UI
EMBED_MODEL = "nomic-embed-text"       # local
LOCAL_MODEL = "qwen3.5:2b"             # local (try "qwen3.5:4b" later)
STT_MODEL = "gemini-3.5-flash-lite"    # Gemini, for voice input only
TOP_K = 6                # for large PDFs
SMALL_DOC_CHUNKS = 14    # up to this many chunks, send everything
MEMORY_TURNS = 3
MAX_UPLOAD_MB = 20
NOT_COVERED = "This is not covered in the document."
BUSY_MESSAGE = "The local model is not responding. Check that Ollama is running."


# Which websites may call this API (the React dev server runs on port 5173)
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")



class NomicEmbeddings(OllamaEmbeddings):
    """nomic-embed-text works better when documents and queries are labelled."""

    def embed_documents(self, texts):
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text):
        return super().embed_documents([f"search_query: {text}"])[0]


embeddings = NomicEmbeddings(model=EMBED_MODEL)
llm = ChatOllama(
    model=LOCAL_MODEL,
    reasoning=False,     # no long "thinking"
    temperature=0.2,
    num_ctx=4096,        # keeps memory use low
    keep_alive="30m",    # keep the model loaded between questions
)
client = genai.Client(api_key=API_KEY)  # raw SDK, only for speech-to-text

# ---------------------------------------------------------------------------
# Prompts (unchanged)
# ---------------------------------------------------------------------------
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

qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions from the pdf given. Read all of it carefully, "
     "then give a short, direct answer. The wording may differ from the question. "
     "If the answer is truly missing, say: This is not covered in the document.\n\n"
     "Text:\n{context}"),
    ("human", "{input}"),
])

router_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Decide what kind of message this is. Reply with ONE word only.\n"
     "CHAT = greetings, thanks, goodbye, or small talk (hi, thanks, how are you).\n"
     "ASK = anything else, including questions and follow-up questions."),
    ("human", "{input}"),
])

chat_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a friendly Handbook Assistant. Reply to the message in one short "
     "sentence, and mention that you can answer questions about the uploaded PDF."),
    ("human", "{input}"),
])

general_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer briefly. "
     "If a name could refer to several people, ask which one is meant. "
     "If you do not clearly know the answer, say: I don't know. "
     "Never guess facts about people."),
    ("human", "{input}"),
])

router_chain = router_prompt | llm
chat_chain = chat_prompt | llm
general_chain = general_prompt | llm

# ---------------------------------------------------------------------------
# Memory on the server (Streamlit's session_state is gone, so we keep our own)
# ---------------------------------------------------------------------------
STORES = {}    # doc_id     -> {"store": vector store, "chunks": int, "pages": int}
SESSIONS = {}  # session_id -> that person's chat history


def get_memory(session_id):
    if session_id not in SESSIONS:
        SESSIONS[session_id] = InMemoryChatMessageHistory()
    return SESSIONS[session_id]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
TRANSIENT_HINTS = ("500", "502", "503", "504", "429", "INTERNAL", "UNAVAILABLE",
                   "RESOURCE_EXHAUSTED", "OVERLOADED", "DEADLINE", "TIMEOUT", "TIMED OUT")


def is_transient(err):
    """True for temporary server-side problems worth retrying."""
    return any(h in str(err).upper() for h in TRANSIENT_HINTS)


def with_retry(fn, tries=5, wait=3, label="Model"):
    """Run fn(). On a temporary error, wait and try again (3s, 6s, 12s, 24s)."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == tries or not is_transient(e):
                raise
            delay = min(wait * 2 ** (attempt - 1), 30)
            logger.warning("%s busy (try %s/%s). Retrying in %ss", label, attempt, tries, delay)
            time.sleep(delay)


def stream_with_retry(make_stream, tries=5, wait=3, label="Model"):
    """Like with_retry, but for streaming.
    Retries only if nothing was sent yet, so text is never repeated."""
    for attempt in range(1, tries + 1):
        sent = False
        try:
            for piece in make_stream():
                if piece:
                    sent = True
                    yield piece
            return
        except Exception as e:
            if sent or attempt == tries or not is_transient(e):
                raise
            delay = min(wait * 2 ** (attempt - 1), 30)
            logger.warning("%s busy (try %s/%s). Retrying in %ss", label, attempt, tries, delay)
            time.sleep(delay)


def raw_text(message):
    """Text of a model reply or chunk, keeping spaces (chunks need them)."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def get_text(message):
    """Return only the text from a full model reply."""
    return raw_text(message).strip()

def is_chitchat(question):
    """Simple word check, so no extra model call is needed."""
    text = question.lower().strip(" .!?")
    return text in {"hi", "hello", "hey", "thanks", "thank you", "bye",
                    "good morning", "good evening", "how are you"}


def transcribe(audio_bytes, mime="audio/wav"):
    response = with_retry(lambda: client.models.generate_content(
        model=STT_MODEL,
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
        logger.exception("gTTS failed")
        return None


# ---------------------------------------------------------------------------
# PDF -> chunks -> vector store
# ---------------------------------------------------------------------------
def build_vectorstore(file_bytes):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        pages = PyPDFLoader(tmp_path).load()
    finally:
        os.remove(tmp_path)

    for p in pages:  # loader pages start at 0, humans count from 1
        p.metadata["page"] = int(p.metadata.get("page", 0)) + 1

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150,
                                          add_start_index=True)
    docs = [d for d in splitter.split_documents(pages) if d.page_content.strip()]
    if not docs:
        raise ValueError("No readable text found in this PDF (is it a scanned image?)")

    store = with_retry(lambda: InMemoryVectorStore.from_documents(docs, embeddings))
    return store, len(docs), len(pages)


def make_retriever(store, threshold, tracker):
    def _retrieve(query: str):
        if not query or not query.strip():
            return []
        total = len(store.store)  # number of chunks in this PDF
        k = total if total <= SMALL_DOC_CHUNKS else TOP_K
        results = store.similarity_search_with_score(query, k=k)
        tracker["best"] = float(results[0][1]) if results else 0.0
        logger.info("Using %s of %s chunks, best score %.3f",
                    len(results), total, tracker["best"])
        kept = [doc for doc, score in results]
        kept.sort(key=lambda d: (d.metadata["page"], d.metadata["start_index"]))
        return kept

    return RunnableLambda(_retrieve)


def build_history_retriever(store, threshold, tracker):
    return create_history_aware_retriever(
        llm, make_retriever(store, threshold, tracker), contextualize_prompt
    )


def build_rag_chain(store, threshold, tracker):
    retriever = build_history_retriever(store, threshold, tracker)
    stuff_chain = create_stuff_documents_chain(llm, qa_prompt)
    gated_answer = RunnableLambda(
        lambda x: NOT_COVERED if not x["context"] else stuff_chain.invoke(x)
    )
    return create_retrieval_chain(retriever, gated_answer)


# ---------------------------------------------------------------------------
# The API
# ---------------------------------------------------------------------------
app = FastAPI(title="Handbook Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UploadResponse(BaseModel):
    doc_id: str
    pages: int
    chunks: int


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)
    doc_id: str
    threshold: float = Field(DEFAULT_THRESHOLD, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    answer: str
    pages: list[int]
    best_score: float | None  # None for small-talk replies
    chit_chat: bool


class TranscribeResponse(BaseModel):
    text: str


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    lang: Literal["en", "ta", "hi"] = "en"


def prepare_chat(req: ChatRequest):
    """Shared start for /chat and /chat/stream."""
    doc = STORES.get(req.doc_id)
    if doc is None:
        raise HTTPException(404, "Unknown doc_id. Upload the PDF first.")
    memory = get_memory(req.session_id)
    memory.messages = memory.messages[-2 * MEMORY_TURNS:]  # keep last 3 Q&A pairs
    return doc, req.question.strip(), memory


@app.get("/health")
def health():
    return {"status": "ok"}


# NOTE: these are plain `def`, not `async def`. They wait on slow things
# (the model, time.sleep), and FastAPI runs plain `def` functions in worker
# threads, so one slow request does not block everyone else.
@app.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    data = file.file.read()
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF is larger than {MAX_UPLOAD_MB} MB.")

    doc_id = hashlib.sha256(data).hexdigest()[:16]  # same PDF -> same id
    if doc_id not in STORES:
        try:
            store, n_chunks, n_pages = build_vectorstore(data)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception:
            logger.exception("PDF processing failed")
            raise HTTPException(503, "Could not process this PDF. Check that Ollama is running.")
        STORES[doc_id] = {"store": store, "chunks": n_chunks, "pages": n_pages}

    doc = STORES[doc_id]
    return UploadResponse(doc_id=doc_id, pages=doc["pages"], chunks=doc["chunks"])


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    doc, question, memory = prepare_chat(req)

    # Small talk: friendly reply, no PDF search
    if is_chitchat(question):
        try:
            reply = with_retry(lambda: chat_chain.invoke({"input": question}))
        except Exception:
            logger.exception("Chit-chat reply failed")
            raise HTTPException(503, BUSY_MESSAGE)
        return ChatResponse(answer=get_text(reply), pages=[], best_score=None, chit_chat=True)

    tracker = {"best": 0.0}
    rag_chain = build_rag_chain(doc["store"], req.threshold, tracker)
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
            config={"configurable": {"session_id": req.session_id}},
        ))
    except Exception:
        logger.exception("RAG chain failed")
        raise HTTPException(503, BUSY_MESSAGE)

    pages = sorted({d.metadata["page"] for d in result["context"]})
    return ChatResponse(
        answer=str(result["answer"]),
        pages=pages,
        best_score=tracker["best"],
        chit_chat=False,
    )


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Same logic as /chat, but sends the answer piece by piece.
    Each line is one JSON object: {"token"}, {"done"} or {"error"}."""
    doc, question, memory = prepare_chat(req)  # 404 is raised before streaming

    def line(data):
        return json.dumps(data) + "\n"

    def generate():
        try:
            if question.lower().startswith("/g "):
                for piece in stream_with_retry(
                    lambda: (raw_text(c) for c in general_chain.stream({"input": question[3:]}))
                ):
                    yield line({"token": piece})
                yield line({"done": True, "pages": [], "best_score": None, "chit_chat": True})
                return
            if is_chitchat(question):
                for piece in stream_with_retry(
                    lambda: (raw_text(c) for c in chat_chain.stream({"input": question}))
                ):
                    yield line({"token": piece})
                yield line({"done": True, "pages": [], "best_score": None, "chit_chat": True})
                return

            tracker = {"best": 0.0}
            retriever = build_history_retriever(doc["store"], req.threshold, tracker)
            history = list(memory.messages)
            context = with_retry(lambda: retriever.invoke(
                {"input": question, "chat_history": history}
            ), label="Retrieval")

            answer = ""
            if not context:
                answer = NOT_COVERED
                yield line({"token": answer})
            else:
                stuff_chain = create_stuff_documents_chain(llm, qa_prompt)
                inputs = {"input": question, "chat_history": history, "context": context}
                for piece in stream_with_retry(lambda: stuff_chain.stream(inputs)):
                    answer += piece
                    yield line({"token": piece})

            # save to memory only after the full answer arrived
            memory.add_user_message(question)
            memory.add_ai_message(answer)

            pages = sorted({d.metadata["page"] for d in context})
            yield line({"done": True, "pages": pages,
                        "best_score": tracker["best"], "chit_chat": False})
        except Exception:
            logger.exception("Streaming chat failed")
            yield line({"error": BUSY_MESSAGE})

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe_audio(file: UploadFile = File(...)):
    audio_bytes = file.file.read()
    if not audio_bytes:
        raise HTTPException(400, "The audio file is empty.")
    mime = (file.content_type or "audio/wav").split(";")[0]
    try:
        text = transcribe(audio_bytes, mime)
    except Exception:
        logger.exception("Speech-to-text failed")
        raise HTTPException(503, "Speech-to-text failed. Please try again.")
    return TranscribeResponse(text=text)


@app.post("/speak")
def speak_text(req: SpeakRequest):
    audio = speak(req.text, req.lang)
    if audio is None:
        raise HTTPException(502, "Could not create the voice answer.")
    return Response(content=audio, media_type="audio/mpeg")


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str):
    """Same as the 'Clear history' button: forget this person's chat."""
    SESSIONS.pop(session_id, None)
    return {"cleared": True}