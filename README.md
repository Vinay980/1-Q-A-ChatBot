<div align="center">

# Q&A Chatbot & RAG Playground

**From simple LLM chat to document-aware conversational AI.**

A hands-on collection of three Streamlit applications exploring Groq-powered chat, Retrieval-Augmented Generation (RAG), vector search, and conversational memory.

<br/>

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-powered-1C3C3C?logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![Hugging_Face](https://img.shields.io/badge/Embeddings-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)

[Explore the apps](#-the-apps) · [Getting started](#-getting-started) · [Project structure](#-project-structure)

</div>

---

## Overview

This repository follows a practical progression through building LLM-powered question-answering systems:

1. **Ask an LLM** — build a basic Q&A chatbot with Groq.
2. **Ground answers in documents** — retrieve relevant content from research-paper PDFs using embeddings and FAISS.
3. **Add conversational context** — chat with uploaded PDFs using ChromaDB, history-aware retrieval, and session-based message history.

Each application is a standalone Streamlit app, so you can explore and run them independently.

## ✨ The Apps

| | Application | What you'll explore |
|---|---|---|
| **01** | [Basic Q&A Chatbot](./1-Q%26A%20Chatbot/) | Groq models, prompt templates, LCEL, configurable generation, LangSmith tracing |
| **02** | [RAG Document Q&A](./2-RAG%20Document%20Q%26A/) | PDF ingestion, text chunking, Hugging Face embeddings, FAISS, retrieval chains |
| **03** | [Conversational RAG](./3-RAG%20Q%26A%20Conversation/) | PDF uploads, Qwen embeddings, ChromaDB, history-aware retrieval, chat history |

### 01 · Basic Q&A Chatbot

A straightforward chatbot that sends a user question to a Groq-hosted model and displays the generated answer.

**Highlights**
- Select between `openai/gpt-oss-20b` and `openai/gpt-oss-120b`.
- Configure temperature and maximum output tokens.
- Compose the prompt → model → parser workflow with LangChain Expression Language (LCEL).
- Configure LangSmith tracing.

**Run it**

```bash
streamlit run "1-Q&A Chatbot/app.py"
```

Add your Groq API key in the app's sidebar.

### 02 · RAG Document Q&A

Ask questions about a local collection of research-paper PDFs. The application indexes document chunks in FAISS and retrieves relevant context for the LLM.

**Under the hood**
1. Load PDFs from `research_papers/` with `PyPDFDirectoryLoader`.
2. Split text into 1,000-character chunks with 200-character overlap.
3. Create embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
4. Index the chunks in a FAISS vector store.
5. Retrieve relevant content and pass it to the Groq model.
6. Inspect the retrieved context in the app.

**Prepare your documents**

Create a `research_papers` directory in the repository root and add your own PDFs:

```text
research_papers/
├── paper-1.pdf
└── paper-2.pdf
```

**Run it**

```bash
streamlit run "2-RAG Document Q&A/app.py"
```

Set `GROQ_API_KEY` in the root `.env` file, then click **Document Embedding** before submitting a question.

### 03 · Conversational RAG

Take document Q&A a step further. Upload PDF files and ask questions that can build on earlier messages in the same session.

**Highlights**
- Extract PDF text with `pypdf`.
- Generate normalized embeddings with `Qwen/Qwen3-Embedding-0.6B`.
- Store and retrieve document vectors with ChromaDB.
- Use a history-aware retriever to reformulate follow-up questions.
- Manage session-specific messages with `RunnableWithMessageHistory` and `InMemoryChatMessageHistory`.
- Display the conversation with Streamlit's chat components.

**Retrieval flow**

```text
PDF upload
    ↓
Text extraction & chunking
    ↓
Hugging Face embeddings
    ↓
ChromaDB vector store
    ↓
Question + conversation history
    ↓
History-aware retriever
    ↓
Relevant document context
    ↓
Groq chat model
    ↓
Answer in the chat interface
```

**Run it**

```bash
streamlit run "3-RAG Q&A Conversation/app.py"
```

Enter your Groq API key, upload PDF files, set a session ID, and start asking questions.

---

## 🧰 Tech Stack

| Technology | Used for |
|---|---|
| **Python 3.14** | Application development |
| **Streamlit** | Interactive web interfaces |
| **LangChain** | Prompts, model orchestration, retrieval chains |
| **LangChain Classic** | Document-combination and retrieval-chain utilities |
| **Groq** | LLM inference via `ChatGroq` |
| **Hugging Face** | Text embedding models |
| **FAISS** | Vector similarity search (App 02) |
| **ChromaDB** | Vector storage and retrieval (App 03) |
| **PyPDF** | PDF text extraction |
| **LangSmith** | Tracing configuration (App 01) |

## 🚀 Getting Started

### Prerequisites

- Python **3.14** (the repository's `.python-version` specifies this version).
- A [Groq API key](https://console.groq.com/keys).
- Internet access to download embedding models on first use.
- Optional: a [LangSmith API key](https://smith.langchain.com/) for tracing in the first app.

### 1. Clone the repository

```bash
git clone https://github.com/Vinay980/1-Q-A-ChatBot.git
cd 1-Q-A-ChatBot
```

### 2. Create a virtual environment

**Windows · PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the repository root. Use `.env.example` as a reference:

```env
GROQ_API_KEY=your_groq_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=your_langsmith_project_name
HF_TOKEN=your_huggingface_token
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

> **API key safety:** Never commit your real `.env` file or expose API keys in source code. Keep credentials private.

**Which app uses what?**

| App | Configuration |
|---|---|
| Basic Q&A | Groq key entered in the sidebar; `LANGCHAIN_API_KEY` is used for LangSmith tracing. |
| RAG Document Q&A | Reads `GROQ_API_KEY` from the root `.env` file. |
| Conversational RAG | Groq key entered in the app interface; embedding model is loaded from Hugging Face. |

The Hugging Face token variables are present in the example environment file, but the current app code does not explicitly read them.

### 5. Launch an app

Run the command for the application you want to explore:

```bash
# 01 — Basic Q&A
streamlit run "1-Q&A Chatbot/app.py"

# 02 — RAG with FAISS
streamlit run "2-RAG Document Q&A/app.py"

# 03 — Conversational RAG with ChromaDB
streamlit run "3-RAG Q&A Conversation/app.py"
```

Streamlit will print the local URL, usually **http://localhost:8501**.

---

## 📁 Project Structure

```text
1-Q-A-ChatBot/
│
├── 1-Q&A Chatbot/
│   └── app.py
│
├── 2-RAG Document Q&A/
│   └── app.py
│
├── 3-RAG Q&A Conversation/
│   ├── app.py
│   └── temp.pdf
│
├── src/
│   └── qa_chatbot/
│       └── __init__.py
│
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 📝 Notes

- Each folder contains an independent Streamlit entry point.
- App 02 expects a `research_papers/` directory at the repository root. Add your own PDF files; this directory is not included.
- App 03 stores conversation history in memory through Streamlit session state. It is not persistent across application restarts.
- Embedding models may need to be downloaded the first time an application runs.
- `requirements.txt` contains dependencies for the examples and currently includes some duplicate entries.
- The Streamlit commands above run the individual app files directly; the `pyproject.toml` script entry is not the launch command for these demos.

## 🗺️ Learning Path

If you're exploring the repository to learn RAG, this is the recommended order:

```text
01 · LLM + Prompting
          ↓
02 · Documents + Embeddings + Vector Search
          ↓
03 · Retrieval + Chat History + Conversational RAG
```

## 👨‍💻 Author

**Vinay Kumar Mahto**

[![GitHub](https://img.shields.io/badge/GitHub-Vinay980-181717?logo=github)](https://github.com/Vinay980)

---

<div align="center">

**Built while learning and experimenting with Generative AI, LangChain, and RAG.**

If you find this repository useful, consider giving it a ⭐

</div>
