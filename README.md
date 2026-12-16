# AI-Powered Q&A and Conversational RAG Applications

A collection of three progressively advanced **Question Answering (Q&A)** applications built with **Python, Streamlit, LangChain, Groq, Hugging Face embeddings, FAISS, and ChromaDB**.

The repository demonstrates the evolution from a basic LLM-powered chatbot to Retrieval-Augmented Generation (RAG), then to conversational RAG that uses chat history to understand follow-up questions about PDF documents.

## Applications

| # | Application | What it does | Main technologies |
| --- | --- | --- | --- |
| 1 | [Basic Q&A Chatbot](./1-Q%26A%20Chatbot/) | Answers general questions using a Groq-hosted LLM. | Streamlit, ChatGroq, LangChain |
| 2 | [RAG Document Q&A](./2-RAG%20Document%20Q%26A/) | Retrieves relevant chunks from a local collection of research-paper PDFs and uses them to answer questions. | Streamlit, FAISS, Hugging Face Embeddings, PyPDFDirectoryLoader, Groq |
| 3 | [Conversational RAG with PDF Uploads](./3-RAG%20Q%26A%20Conversation/) | Lets users upload PDFs and ask follow-up questions with session-based in-memory chat history. | Streamlit, ChromaDB, Hugging Face Embeddings, PyPDF, history-aware retrieval, Groq |

## Key Concepts Demonstrated

- **LLM integration:** calling Groq-hosted language models through LangChain's `ChatGroq`.
- **Prompt engineering:** structuring system and user messages with `ChatPromptTemplate`.
- **LCEL:** composing model workflows with the pipe operator.
- **Document ingestion:** loading PDF documents and extracting their text.
- **Text splitting:** dividing documents into overlapping chunks with `RecursiveCharacterTextSplitter`.
- **Embeddings:** converting text into vector representations using Hugging Face embedding models.
- **Vector stores:** indexing and retrieving document chunks with FAISS and Chroma.
- **Retrieval-Augmented Generation:** grounding answers in retrieved document context.
- **Conversational retrieval:** rewriting follow-up questions using chat history before retrieval.
- **Session-based memory:** maintaining in-memory conversation history with `RunnableWithMessageHistory` and Streamlit session state.
- **Observability:** configuring LangSmith tracing in the basic Q&A application.

---

## 1. Basic Q&A Chatbot with Groq

**Folder:** `1-Q&A Chatbot/`

A simple chatbot that accepts a question and generates an answer using a selected Groq model.

### Features

- Streamlit interface with a settings sidebar.
- Password-masked Groq API key input.
- Model selection:
  - `openai/gpt-oss-20b`
  - `openai/gpt-oss-120b`
- Adjustable temperature and maximum output tokens.
- Prompt construction with `ChatPromptTemplate`.
- LCEL chain: prompt → ChatGroq → `StrOutputParser`.
- LangSmith tracing configuration.

### Run

From the repository root:

```bash
streamlit run "1-Q&A Chatbot/app.py"
```

Enter your Groq API key in the sidebar, select a model, adjust the generation settings, and submit a question.

---

## 2. RAG Document Q&A with FAISS

**Folder:** `2-RAG Document Q&A/`

This application answers questions using information retrieved from PDF research papers stored locally in a folder named `research_papers`.

### How it works

1. Load PDF files from the `research_papers/` directory using `PyPDFDirectoryLoader`.
2. Process up to the first 50 loaded documents.
3. Split the document content into chunks using `RecursiveCharacterTextSplitter` with a chunk size of 1,000 characters and an overlap of 200 characters.
4. Generate embeddings with Hugging Face's `sentence-transformers/all-MiniLM-L6-v2` model.
5. Store the embedded chunks in a FAISS vector store.
6. Retrieve relevant chunks for the user's question.
7. Pass the retrieved context and question to the Groq LLM through a document-combination and retrieval chain.
8. Display the generated answer and provide an expandable view of the retrieved document context.

### Features

- Local PDF ingestion from a directory.
- Hugging Face sentence-transformer embeddings.
- FAISS similarity search.
- Retrieval chain built with LangChain.
- Response-time measurement.
- Expandable retrieved-context inspection.

### Prepare PDF documents

Create the following directory at the repository root and add your PDF research papers:

```text
research_papers/
├── paper-1.pdf
├── paper-2.pdf
└── paper-3.pdf
```

The directory is not included in the repository; supply your own PDFs.

### Run

```bash
streamlit run "2-RAG Document Q&A/app.py"
```

This application reads `GROQ_API_KEY` from the root `.env` file. Click **Document Embedding** before asking a question.

---

## 3. Conversational RAG with PDF Uploads and Chat History

**Folder:** `3-RAG Q&A Conversation/`

An interactive PDF question-answering application that combines document retrieval with conversation history. It uses the context of previous messages to help interpret follow-up questions.

### Features

- Upload PDF files through Streamlit's file uploader.
- Extract PDF page text with `pypdf`.
- Split extracted text into overlapping chunks (1,000 characters with 200-character overlap).
- Generate normalized embeddings using `Qwen/Qwen3-Embedding-0.6B` from Hugging Face.
- Store document vectors in ChromaDB.
- Retrieve the top four relevant chunks for a query.
- Use a history-aware retriever to turn context-dependent follow-up questions into standalone questions.
- Use `RunnableWithMessageHistory` and `InMemoryChatMessageHistory` for session-based conversation history.
- Display the interaction using Streamlit's chat interface.

### Conversational RAG flow

```text
PDF upload
    |
    v
PDF text extraction
    |
    v
Text splitting
    |
    v
Hugging Face embeddings
    |
    v
Chroma vector store
    |
    v
User question + chat history
    |
    v
History-aware question reformulation
    |
    v
Retriever
    |
    v
Retrieved context + question + chat history
    |
    v
Groq LLM
    |
    v
Answer in Streamlit chat
```

### Run

```bash
streamlit run "3-RAG Q&A Conversation/app.py"
```

Enter your Groq API key, upload PDF documents, provide a session ID, and ask questions about the uploaded content. The selected session's history is held in Streamlit's in-memory session state while the app process is running.

---

## Tech Stack

| Technology | Role in the project |
| --- | --- |
| Python 3.14 | Application language (repository `.python-version`) |
| Streamlit | Web UI and chat interface |
| LangChain | LLM, prompt, retrieval, and chain orchestration |
| LangChain Classic | Document and retrieval chain utilities |
| LangChain Groq | Groq chat-model integration |
| Groq | LLM inference |
| Hugging Face | Text embedding models |
| FAISS | Vector similarity search in Application 2 |
| ChromaDB | Vector storage and retrieval in Application 3 |
| PyPDF / PyPDFDirectoryLoader | PDF text extraction and ingestion |
| LangSmith | Tracing configuration in Application 1 |
| python-dotenv | Environment variable loading |

## Project Structure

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

Each application is a separate Streamlit entry point. Run the relevant `app.py` file from the repository root.

## Prerequisites

- Python **3.14** (the repository's `.python-version` specifies `3.14`).
- A Groq API key: [Get a Groq API key](https://console.groq.com/keys).
- Internet access when downloading Hugging Face embedding models for the first run.
- A Hugging Face account/token may be required depending on model access and environment configuration.
- Optional: a LangSmith API key for tracing the first application.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Vinay980/1-Q-A-ChatBot.git
cd 1-Q-A-ChatBot
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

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

Configuration notes:

- **Application 1:** asks for the Groq API key in the Streamlit sidebar and reads `LANGCHAIN_API_KEY` for LangSmith tracing.
- **Application 2:** reads `GROQ_API_KEY` from the environment and stops with an error if it is missing.
- **Application 3:** asks for the Groq API key in the Streamlit interface. Its embedding model is loaded from Hugging Face.
- The example file lists Hugging Face token variables, but the current application code does not explicitly read either token.

Never commit your real `.env` file or API credentials. Keep the placeholder values in `.env.example`.

## Run an Application

Run one application at a time from the repository root:

```bash
# 1. Basic Groq Q&A
streamlit run "1-Q&A Chatbot/app.py"

# 2. RAG over local research papers (prepare research_papers/ first)
streamlit run "2-RAG Document Q&A/app.py"

# 3. Conversational RAG with uploaded PDFs
streamlit run "3-RAG Q&A Conversation/app.py"
```

Streamlit prints a local address, typically [http://localhost:8501](http://localhost:8501), which you can open in your browser.

## Notes and Current Implementation

- The three applications are independent demos and have separate entry points.
- Application 2 requires a local `research_papers/` directory containing PDF files; this directory is not currently part of the repository.
- Application 3 keeps chat history in memory. It is not a persistent database, so history is not designed to survive a process restart.
- The applications download or initialize embedding models locally; the first run may take longer.
- The repository includes a `requirements.txt` with the dependencies used across the examples. Some packages are listed more than once.
- The `pyproject.toml` currently contains project metadata and a placeholder script entry; the documented Streamlit commands run the individual application files directly.

## Author

**Vinay Kumar Mahto**

- GitHub: [@Vinay980](https://github.com/Vinay980)
- Repository: [1-Q-A-ChatBot](https://github.com/Vinay980/1-Q-A-ChatBot)
