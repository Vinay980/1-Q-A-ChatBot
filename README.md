<div align="center">

# Q&A Chatbot & AI Search Playground

**From LLM-powered chat to document-aware RAG and tool-using AI agents.**

A collection of four hands-on Streamlit applications exploring Groq-powered chat, Retrieval-Augmented Generation (RAG), conversational memory, web and research search, and agentic tool use with LangChain.

<br/>

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-powered-1C3C3C?logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![Hugging Face](https://img.shields.io/badge/Embeddings-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-00599C)
![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-FF6F00)

[Explore the apps](#-the-apps) · [Getting started](#-getting-started) · [Project structure](#-project-structure)

</div>

---

## Overview

This repository documents a practical progression in building LLM-powered applications, from a simple chatbot to retrieval-augmented and tool-using AI systems.

| Stage | Application | Main concepts |
|---|---|---|
| 01 | Basic Q&A Chatbot | Groq LLMs, prompt templates, LCEL, model configuration |
| 02 | RAG Document Q&A | PDF ingestion, chunking, embeddings, FAISS retrieval |
| 03 | Conversational RAG | PDF uploads, Qwen embeddings, ChromaDB, history-aware retrieval |
| 04 | Search Engine with Tools & Agents | LangChain agents, tool calling, web search, Wikipedia, ArXiv, documentation RAG |

Each application has its own Streamlit entry point and can be run independently.

## ✨ The Apps

### 01 · Basic Q&A Chatbot

A simple LLM-powered chatbot that sends user questions to Groq-hosted models and displays generated responses.

**What it includes**
- Choose between `openai/gpt-oss-20b` and `openai/gpt-oss-120b`.
- Configure temperature and maximum output tokens.
- Build the prompt → model → output parser pipeline with LangChain Expression Language (LCEL).
- Configure LangSmith tracing for observability.

**Run it**

```bash
streamlit run "1-Q&A Chatbot/app.py"
```

Enter your Groq API key in the sidebar.

### 02 · RAG Document Q&A

Ask questions about a local collection of research-paper PDFs. The app creates embeddings for document chunks, stores them in FAISS, and retrieves relevant context for question answering.

**RAG pipeline**
1. Load PDF files from the root `research_papers/` directory using `PyPDFDirectoryLoader`.
2. Split documents into 1,000-character chunks with 200-character overlap.
3. Generate embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
4. Store document vectors in FAISS.
5. Retrieve relevant chunks and pass them to the Groq model.
6. Inspect retrieved document context alongside the answer.

**Prepare your documents**

Create a `research_papers` folder in the repository root and add PDF files:

```text
research_papers/
├── paper-1.pdf
└── paper-2.pdf
```

**Run it**

```bash
streamlit run "2-RAG Document Q&A/app.py"
```

This app reads `GROQ_API_KEY` from the root `.env` file. Click **Document Embedding** to build the vector store before asking questions.

### 03 · Conversational RAG with PDF Uploads

A conversational document Q&A application that combines PDF text extraction, vector retrieval, and chat history to handle follow-up questions.

**What it includes**
- PDF upload through Streamlit.
- PDF text extraction using `pypdf`.
- Normalized embeddings with `Qwen/Qwen3-Embedding-0.6B`.
- ChromaDB vector storage with a retriever configured to return relevant chunks.
- History-aware question reformulation using `create_history_aware_retriever`.
- Conversational question answering with `RunnableWithMessageHistory`.
- Session-specific in-memory chat history using `InMemoryChatMessageHistory`.

**Retrieval flow**

```text
PDF upload
    ↓
PDF text extraction
    ↓
Text splitting and chunking
    ↓
Qwen embeddings
    ↓
ChromaDB vector store
    ↓
History-aware retrieval
    ↓
Relevant document context + chat history
    ↓
Groq LLM
    ↓
Context-aware answer
```

**Run it**

```bash
streamlit run "3-RAG Q&A Conversation/app.py"
```

Enter your Groq API key, upload PDF documents, provide a session ID, and ask questions about the document content.

### 04 · Search Engine with Tools & Agents

A tool-using AI research assistant built with LangChain's `create_agent`. The agent selects from specialized tools according to the user's question.

**Available tools**

| Tool | Purpose |
|---|---|
| **DuckDuckGo Search** | Search the web and return relevant result titles, summaries, and URLs |
| **Wikipedia Search** | Find a Wikipedia page and retrieve a short summary |
| **ArXiv Search** | Find academic research papers, authors, publication dates, abstracts, and links |
| **LangSmith Documentation Search** | Retrieve relevant content from LangSmith documentation using a local RAG pipeline |

**How the documentation RAG tool works**
1. Load the LangSmith documentation website with `WebBaseLoader`.
2. Split the loaded content into chunks.
3. Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
4. Create a FAISS vector store.
5. Retrieve relevant documentation chunks when the agent calls the LangSmith search tool.

The retriever is cached with Streamlit's `st.cache_resource` so the documentation index does not need to be rebuilt on every rerun.

**Agent workflow**

```text
User question
     ↓
LangChain agent (Groq LLM)
     ↓
Select the relevant tool
     ├── DuckDuckGo web search
     ├── Wikipedia search
     ├── ArXiv research search
     └── LangSmith documentation RAG
     ↓
Tool results
     ↓
Agent composes an answer
     ↓
Streamlit chat interface
```

**Run it**

```bash
streamlit run "4-Search Engine/app.py"
```

Enter your Groq API key in the sidebar. The app uses the `openai/gpt-oss-20b` model through Groq.

The folder also contains `tools_agents.ipynb`, a notebook for exploring the search tools and agent workflow.

---

## 🧰 Tech Stack

| Technology | How it's used |
|---|---|
| **Python 3.14** | Application development |
| **Streamlit** | Interactive chatbot and search interfaces |
| **LangChain** | Prompting, model orchestration, tools, and agents |
| **LangChain Classic** | Retrieval and document-combination chain utilities |
| **LangChain Groq** | Groq model integration |
| **Groq** | LLM inference |
| **Hugging Face** | Sentence Transformer and Qwen embedding models |
| **FAISS** | Vector similarity search in Apps 02 and 04 |
| **ChromaDB** | Vector storage and retrieval in App 03 |
| **PyPDF** | PDF text extraction |
| **DuckDuckGo Search** | Web search tool |
| **Wikipedia** | General knowledge search tool |
| **ArXiv** | Academic paper search tool |
| **LangSmith** | LLM tracing configuration in App 01 |
| **WebBaseLoader** | Loading LangSmith documentation for retrieval in App 04 |

## 🚀 Getting Started

### Prerequisites

- Python **3.14** (as specified in `.python-version`).
- A [Groq API key](https://console.groq.com/keys).
- Internet access for web/search tools and downloading embedding models on first use.
- Optional: a [LangSmith API key](https://smith.langchain.com/) for tracing in App 01.

### 1. Clone the repository

```bash
git clone https://github.com/Vinay980/1-Q-A-ChatBot.git
cd 1-Q-A-ChatBot
```

### 2. Create and activate a virtual environment

**Windows · PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS · Linux**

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
USER_AGENT=MyLangChainRAGBot/1.0
```

**Configuration by application**

| App | Configuration |
|---|---|
| 01 · Basic Q&A | Enter the Groq key in the sidebar. LangSmith tracing reads `LANGCHAIN_API_KEY`. |
| 02 · RAG Document Q&A | Reads `GROQ_API_KEY` from the root `.env` file. |
| 03 · Conversational RAG | Enter the Groq key in the app interface. |
| 04 · Search Engine | Enter the Groq key in the sidebar; the app also loads values from the root `.env` file. |

The Hugging Face token variables are included in the example configuration, but the current application code does not explicitly read them.

> **Keep credentials safe:** Never commit your real `.env` file or expose API keys in source code. Keep secrets private.

### 5. Run an application

Start the app you want to explore:

```bash
# 01 — Basic Q&A Chatbot
streamlit run "1-Q&A Chatbot/app.py"

# 02 — RAG Document Q&A with FAISS
streamlit run "2-RAG Document Q&A/app.py"

# 03 — Conversational RAG with ChromaDB
streamlit run "3-RAG Q&A Conversation/app.py"

# 04 — Search Engine with Tools & Agents
streamlit run "4-Search Engine/app.py"
```

Streamlit will display a local URL, usually **http://localhost:8501**.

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
├── 4-Search Engine/
│   ├── app.py
│   └── tools_agents.ipynb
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

## 📝 Implementation Notes

- Each numbered folder contains an independent Streamlit application.
- App 02 expects a `research_papers/` directory in the repository root. Add your own PDFs; the directory is not included.
- App 03 keeps chat history in memory for the current Streamlit session. It is not persistent across application restarts.
- App 03 currently accepts multiple PDF uploads, but its extraction loop needs to be adjusted to process every uploaded file; the current implementation extracts pages from the last uploaded PDF only.
- App 04 downloads and indexes LangSmith documentation when its cached retriever is first initialized. It requires network access for this step and for the external search tools.
- Embedding models may take time to download the first time they are used.
- The repository's `requirements.txt` includes some duplicate dependency entries.
- The apps are launched directly with Streamlit commands; the `pyproject.toml` script entry is not the launch command for these demos.

## 🗺️ Learning Path

Explore the applications in order to understand how the concepts build on one another:

```text
01 · LLMs, Prompt Templates & LCEL
                 ↓
02 · Document Loading, Embeddings & Vector Search
                 ↓
03 · Conversational RAG & Chat History
                 ↓
04 · Tool Calling, Search Agents & Documentation RAG
```

## 👨‍💻 Author

**Vinay Kumar Mahto**

[![GitHub](https://img.shields.io/badge/GitHub-Vinay980-181717?logo=github)](https://github.com/Vinay980)

---

<div align="center">

**Built while learning and experimenting with Generative AI, LangChain, RAG, and AI agents.**

If you find this repository useful, consider giving it a ⭐

</div>
