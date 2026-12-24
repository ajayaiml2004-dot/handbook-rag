# 📘 Handbook Assistant

**Stop scrolling through PDFs. Just ask.**

Upload a handbook, policy or manual, ask by typing or speaking, and get a short answer with page references. Run it with a **local model** or with **Google Gemini**.

## 📸 Demo

**1. Upload a PDF**

<img width="1118" height="802" alt="Upload" src="https://github.com/user-attachments/assets/9b5aee09-12ee-41d8-a534-f1ac7a0a55df" />

**2. Ask a question**

<img width="1165" height="799" alt="answer" src="https://github.com/user-attachments/assets/ce1ef3a6-eb18-4fcd-97b1-b90ea4305b6d" />



## ✨ Features

- **Answers from your document** using Retrieval-Augmented Generation (RAG), with page references
- **Local or cloud:** Ollama or Gemini behind the same React interface
- **Follow-up questions** that understand what "it" refers to
- **Live streaming** replies
- **Voice** input and spoken answers (English, Tamil, Hindi)
- **General questions** in the local version: start your message with `/g`

## 🧠 How it works

```mermaid
flowchart LR
    A[PDF] --> B[Chunks] --> C[Embeddings] --> D[(Vector store)]
    Q[Question] --> E[Retrieve relevant chunks]
    D --> E --> F[LLM] --> G[Answer + pages]
```

## ⚖️ Two backends

| | `main.py` (local) | `main_gemini.py` (cloud) |
|---|---|---|
| Answer model | `qwen3.5:2b` | Gemini |
| Embeddings | `nomic-embed-text` | Gemini |
| Retrieval | Small PDFs sent in full, top matches for large ones | Top matches with a similarity threshold |
| Voice input | Gemini | Gemini |

## 🛠️ Tech stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)

| Layer | Tools |
|---|---|
| Frontend | React |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| RAG framework | LangChain |
| Local models | Ollama, `qwen3.5:2b`, `nomic-embed-text` |
| Cloud models | Google Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`) |
| PDF processing | PyPDFLoader (pypdf), RecursiveCharacterTextSplitter |
| Vector store | LangChain InMemoryVectorStore |
| Voice | Gemini speech-to-text, gTTS |
| Version control | Git, GitHub |

## 🧩 Concepts used

| Concept | What it does here |
|---|---|
| Retrieval-Augmented Generation (RAG) | Answers using text retrieved from your PDF |
| Chunking with overlap | Splits the PDF into small pieces without losing context at the edges |
| Embeddings | Turns text into vectors that capture meaning |
| Semantic search | Finds the chunks closest in meaning to the question |
| Vector store | Holds the chunk vectors for searching |
| History-aware retrieval | Rewrites follow-ups into standalone questions |
| Conversation memory | Keeps the recent questions and answers |
| Prompt engineering | Keeps PDF answers tied to the retrieved text |
| Local LLM inference | Runs the answer and embedding models with Ollama |
| Streaming | Shows the reply as it is generated |
| Speech-to-text and text-to-speech | Lets you speak questions and hear answers |

## 📁 Project structure

```
Handbook-rag/
├── backend/
│   ├── main.py             # FastAPI app with local models (Ollama)
│   ├── main_gemini.py      # FastAPI app with Google Gemini
│   └── requirements.txt    # Python dependencies
├── frontend/               # React user interface
├── demo/                   # earlier Streamlit versions
├── .gitignore
└── README.md
```

## ⚠️ Limitations

- Scanned PDFs are not supported.
- The small local model can miss exceptions and conditions, so check important answers against the page shown.
- The local version is not fully offline: voice features use Google services.

## 🔭 Next steps

- OCR for scanned documents
- Better embeddings for non-English PDFs
- A test set to measure answer accuracy
