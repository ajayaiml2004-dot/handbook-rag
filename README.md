# 📘 Handbook Assistant

**Chat with any PDF by typing or speaking.** Upload a handbook, policy document or manual, and ask questions in plain language. The assistant answers **only from your document**, shows the **source page numbers**, and says *"not covered"* when the answer isn't there.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/Built%20with-LangChain-1C3C3C)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google&logoColor=white)

---

## ✨ Features

- **Grounded answers (RAG):** answers come from retrieved chunks of your PDF, not from the model's general knowledge.
- **Source citations:** every answer shows the page numbers it was based on.
- **Follow-up questions:** ask *"What is the leave policy?"* then *"Can I carry it forward?"*. The app rewrites the follow-up into a full question before searching.
- **"Not covered" guardrail:** a similarity threshold stops the app from answering questions the document doesn't cover, and skips the LLM call entirely in that case.
- **Voice in and out:** ask with your microphone (Gemini speech-to-text) and hear the answer read aloud (gTTS) in English, Tamil or Hindi.
- **Chat memory:** remembers the last 3 question-and-answer pairs.
- **Resilient API calls:** retries with exponential backoff on temporary Gemini errors (500, 503, 429) and shows a friendly message if the service stays down.
- **Tunable at runtime:** adjust the similarity threshold from the sidebar and see the best match score under every answer.

---

## 🧠 How it works

```mermaid
flowchart TD
    A[Upload PDF] --> B[PyPDFLoader<br/>one Document per page]
    B --> C[RecursiveCharacterTextSplitter<br/>800 chars, 150 overlap]
    C --> D[Gemini embeddings]
    D --> E[(InMemoryVectorStore)]

    Q[Question: text or voice] --> H{Follow-up?}
    H -- yes --> R[History-aware retriever<br/>rewrites to a standalone question]
    H -- no --> S
    R --> S[Retriever: top 2 chunks<br/>+ score threshold]
    E --> S
    S --> G{Any chunk above<br/>threshold?}
    G -- no --> N["'Not covered in the document'"]
    G -- yes --> L[Stuff documents chain<br/>Gemini answers from context only]
    L --> O[Answer + page numbers + voice]
    N --> O
```

**Indexing (once per PDF):** the PDF is loaded page by page, split into overlapping chunks so meaning isn't lost at boundaries, embedded into vectors, and stored in memory. The index is cached with `st.cache_resource`, so it isn't rebuilt on every interaction.

**Answering (every question):** the question is embedded and compared with every chunk by similarity. If no chunk passes the threshold, the app answers *"not covered"* without calling the LLM. Otherwise the best chunks are placed into a strict prompt ("answer using ONLY the context") and Gemini writes a short answer.

---

## 🧩 LangChain concepts used

| Concept | Where it is used |
|---|---|
| Document Loader (`PyPDFLoader`) | Reads the PDF into per-page `Document` objects with metadata |
| Text Splitter (`RecursiveCharacterTextSplitter`) | Chunking with overlap |
| Embeddings (`GoogleGenerativeAIEmbeddings`) | Turns text into vectors |
| Vector Store (`InMemoryVectorStore`) | Similarity search with scores |
| Retriever (custom, via `RunnableLambda`) | Top-k search with a score threshold |
| `create_history_aware_retriever` | Rewrites follow-up questions using chat history |
| `create_stuff_documents_chain` | Puts retrieved chunks into the prompt and calls the LLM |
| `create_retrieval_chain` | Joins retrieval and answering into one pipeline |
| `ChatPromptTemplate`, `MessagesPlaceholder` | Prompt design with a slot for chat history |
| `RunnableWithMessageHistory` | Automatic chat memory |
| LCEL and Runnables | Composing steps (`RunnableLambda`, `StrOutputParser`) |

---

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain (`langchain-core`, `langchain-classic`, `langchain-community`) |
| LLM and embeddings | Google Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`) |
| Speech-to-text | Gemini via the `google-genai` SDK |
| Text-to-speech | gTTS |
| PDF parsing | pypdf |

---

## 🚀 Getting started

### 1. Clone and set up

```bash
git clone <your-repo-url>
cd Handbook-rag

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Add your API key

Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/) and create a `.env` file in the project folder:

```
GEMINI_API_KEY=your_key_here
```

> `.env` is listed in `.gitignore`. Never commit your key.

### 3. Run

```bash
streamlit run app_langchain.py
```

Then open the local URL Streamlit prints, upload a PDF, and start asking.

---

## ⚙️ Configuration

Edit these constants at the top of `app_langchain.py`:

| Setting | Default | What it does |
|---|---|---|
| `DEFAULT_THRESHOLD` | `0.6` | Minimum similarity score. Below it, the app says "not covered". Also adjustable in the sidebar. |
| `TOP_K` | `2` | Number of chunks retrieved per question |
| `MEMORY_TURNS` | `3` | How many past Q&A pairs the app remembers |
| `EMBED_MODEL` | `models/gemini-embedding-001` | Embedding model |
| `GEN_MODEL` | `gemini-3.5-flash-lite` | Answer and transcription model |

**Tuning tip:** ask a question you know is in the PDF and one that isn't, and compare the *Best score* shown under each answer. Set the threshold between the two.

---

## 📁 Project structure

```
Handbook-rag/
├── app_langchain.py     # the full app
├── requirements.txt     # dependencies
├── .gitignore           # keeps secrets and local files out of git
├── .env                 # your API key (not committed)
└── README.md
```

---

## ⚠️ Known limitations

- **Scanned PDFs** (images of text) won't work without OCR, since there is no text to extract.
- **In-memory index:** the vector store is lost when the app restarts. A persistent store like Chroma or FAISS would fix that.
- **Complex-script PDFs:** some PDFs (for example certain Tamil documents) store text in an order that extracts garbled. This comes from how the PDF was created, not from the app.
- **The voice language selector** only controls the text-to-speech voice. The language of the written answer follows the question.
- **Depends on the Gemini API:** if Google's service is down, answers fail after the retries are used up.

---

## 🗺️ Roadmap

- [ ] Persistent vector store (Chroma / FAISS)
- [ ] Streaming answers
- [ ] Support for multiple PDFs
- [ ] OCR for scanned documents
- [ ] Re-ranking and hybrid (keyword + vector) search
- [ ] Evaluation of answer quality
- [ ] Fine-tuning experiments

---

## 📄 License

Add a license of your choice (for example MIT) before sharing publicly.