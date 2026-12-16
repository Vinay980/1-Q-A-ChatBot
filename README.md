# Enhanced Q&A Chatbot with Groq

A lightweight AI-powered question-and-answer chatbot built with **Streamlit**, **LangChain**, and **Groq**. Ask questions in a simple web interface and receive responses from a selectable Groq-hosted language model.

## Features

- **Interactive Streamlit interface** for submitting questions.
- **Groq LLM integration** through LangChain's `ChatGroq` integration.
- **Model selection** between:
  - `openai/gpt-oss-20b`
  - `openai/gpt-oss-120b`
- **Configurable generation settings**:
  - Temperature (0.0–1.0)
  - Maximum response tokens (50–300)
- **Prompt-based responses** using `ChatPromptTemplate`.
- **LangSmith tracing** for monitoring and debugging LangChain runs.

## Tech Stack

| Technology | Purpose |
| --- | --- |
| Python | Application language |
| Streamlit | Web interface |
| LangChain | Prompt and model orchestration |
| `langchain-groq` | Connects LangChain to Groq models |
| Groq API | LLM inference |
| LangSmith | Optional LangChain tracing and observability |
| python-dotenv | Loads environment variables from `.env` |

## Project Structure

```text
1-Q-A-ChatBot/
├── app.py
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
└── src/
    └── qa_chatbot/
        └── __init__.py
```

The Streamlit application is launched from the root-level `app.py`.

## Prerequisites

- Python **3.14 or newer** (as specified in `pyproject.toml`).
- A [Groq API key](https://console.groq.com/keys).
- A [LangSmith API key](https://smith.langchain.com/) for the tracing configuration used by this project.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Vinay980/1-Q-A-ChatBot.git
cd 1-Q-A-ChatBot
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**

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

### 4. Configure LangSmith

Create a `.env` file in the project root using `.env.example` as a reference:

```env
LANGCHAIN_API_KEY=your_langsmith_api_key
GROQ_API_KEY=your_groq_api_key
```

The current app reads `LANGCHAIN_API_KEY` from the environment for LangSmith tracing. The Groq key is entered separately in the app's sidebar; the `GROQ_API_KEY` entry in `.env` is a reference placeholder and is not currently read by `app.py`.

Keep your real `.env` file private. Do not commit API keys to GitHub.

### 5. Run the application

From the repository root, run:

```bash
streamlit run app.py
```

Streamlit will display a local URL (usually [http://localhost:8501](http://localhost:8501)) where you can open the chatbot.

## How to Use

1. Open the app in your browser.
2. Enter your **Groq API key** in the password-protected field in the sidebar.
3. Choose either `openai/gpt-oss-20b` or `openai/gpt-oss-120b`.
4. Adjust the **Temperature** and **Max Tokens** sliders as needed.
5. Enter a question in the input field and submit it.
6. Read the generated answer in the main interface.

## How It Works

The application uses a simple LangChain Expression Language (LCEL) pipeline:

```text
User question
     |
     v
ChatPromptTemplate
     |
     v
ChatGroq
     |
     v
StrOutputParser
     |
     v
Generated answer in Streamlit
```

1. `ChatPromptTemplate` combines a system instruction with the user's question.
2. `ChatGroq` sends the prompt to the selected Groq model using the supplied API key and generation settings.
3. `StrOutputParser` converts the model output into a plain string.
4. Streamlit displays the answer.

## Current Scope

This project currently handles one question per submission. It does not yet implement persistent chat history, document upload, retrieval-augmented generation (RAG), or streaming output.

## Author

**Vinay Kumar Mahto**

- GitHub: [@Vinay980](https://github.com/Vinay980)
- Project: [1-Q-A-ChatBot](https://github.com/Vinay980/1-Q-A-ChatBot)
