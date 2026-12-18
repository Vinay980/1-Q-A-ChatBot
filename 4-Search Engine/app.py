
import streamlit as st
import os
import arxiv
import wikipedia

from dotenv import load_dotenv
from ddgs import DDGS

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent

from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. Environment Setup
# ==========================================

load_dotenv()

os.environ["USER_AGENT"] = "MyLangChainSearchBot/1.0"


# ==========================================
# 2. ArXiv Search Tool
# ==========================================

@tool
def arxiv_search(query: str) -> str:
    """Search academic research papers on ArXiv."""

    try:
        search = arxiv.Search(
            query=query,
            max_results=3,
            sort_by=arxiv.SortCriterion.Relevance
        )

        client = arxiv.Client()
        results = client.results(search)

        papers = []

        for paper in results:
            papers.append(
                f"Title: {paper.title}\n"
                f"Authors: {', '.join(str(a) for a in paper.authors)}\n"
                f"Published: {paper.published}\n"
                f"Summary: {paper.summary}\n"
                f"URL: {paper.entry_id}"
            )

        return "\n\n".join(papers) if papers else "No research papers found."

    except Exception as e:
        return f"ArXiv search failed: {str(e)}"


# ==========================================
# 3. Wikipedia Search Tool
# ==========================================

@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia and retrieve a short summary."""

    try:
        search_results = wikipedia.search(query, results=1)

        if not search_results:
            return "No Wikipedia results found."

        summary = wikipedia.summary(
            search_results[0],
            sentences=3,
            auto_suggest=False
        )

        return summary[:1000]

    except wikipedia.exceptions.DisambiguationError as e:
        return f"Multiple Wikipedia pages found: {', '.join(e.options[:5])}"

    except wikipedia.exceptions.PageError:
        return "No matching Wikipedia page found."

    except Exception as e:
        return f"Wikipedia search failed: {str(e)}"


# ==========================================
# 4. DuckDuckGo Search Tool
# ==========================================

@tool
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo."""

    try:
        results = DDGS().text(query, max_results=5)

        if not results:
            return "No search results found."

        return "\n\n".join(
            f"Title: {item.get('title', '')}\n"
            f"Body: {item.get('body', '')}\n"
            f"URL: {item.get('href', '')}"
            for item in results
        )

    except Exception as e:
        return f"Search failed: {str(e)}"


# ==========================================
# 5. LangSmith RAG Setup
# ==========================================

@st.cache_resource
def get_retriever():

    loader = WebBaseLoader(
        "https://docs.smith.langchain.com/"
    )

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    documents = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = FAISS.from_documents(
        documents,
        embeddings
    )

    return vectordb.as_retriever()


# ==========================================
# 6. LangSmith Retriever Tool
# ==========================================

@tool
def langsmith_search(query: str) -> str:
    """Search LangSmith documentation using the local vector database."""

    try:
        retriever = get_retriever()
        docs = retriever.invoke(query)

        if not docs:
            return "No relevant LangSmith documentation found."

        return "\n\n".join(
            doc.page_content for doc in docs
        )

    except Exception as e:
        return f"LangSmith search failed: {str(e)}"


# ==========================================
# 7. Combine All Tools
# ==========================================

tools = [
    arxiv_search,
    wikipedia_search,
    duckduckgo_search,
    langsmith_search
]


# ==========================================
# 8. Streamlit Application
# ==========================================

st.set_page_config(
    page_title="LangChain Search Agent",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 LangChain - Chat with Search")

st.markdown("""
In this application, an AI agent uses different search tools
to answer questions.

**Available Tools:**
- Wikipedia Search
- ArXiv Research Papers
- DuckDuckGo Web Search
- LangSmith RAG Search
""")


# ==========================================
# 9. Sidebar Settings
# ==========================================

st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter your Groq API Key:",
    type="password",
    value=os.getenv("GROQ_API_KEY", "")
)


# ==========================================
# 10. Initialize Chat History
# ==========================================

if "messages" not in st.session_state:

    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hi! I'm an AI research assistant. I can search the web, Wikipedia, ArXiv, and LangSmith documentation. How can I help you?"
        }
    ]


# ==========================================
# 11. Display Chat History
# ==========================================

for msg in st.session_state.messages:

    st.chat_message(msg["role"]).write(
        msg["content"]
    )


# ==========================================
# 12. User Chat Input
# ==========================================

if prompt := st.chat_input("Ask me anything..."):

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    st.chat_message("user").write(prompt)

    if not api_key:

        st.warning("Please enter your Groq API key in the sidebar.")

    else:

        try:

            # Initialize Groq LLM
            llm = ChatGroq(
                api_key=api_key,
                model="openai/gpt-oss-20b",
                temperature=0
            )

            # Create Search Agent
            search_agent = create_agent(
                model=llm,
                tools=tools,
                system_prompt=(
                    "You are a helpful AI research assistant. "
                    "Use Wikipedia for general knowledge, ArXiv for "
                    "academic research, DuckDuckGo for web searches, "
                    "and LangSmith search for LangSmith documentation. "
                    "Select the appropriate tool based on the question. "
                    "Provide accurate, clear, and concise answers. "
                    "Do not invent search results."
                )
            )

            # Execute Agent
            with st.chat_message("assistant"):

                with st.spinner("Searching for an answer..."):

                    response = search_agent.invoke(
                        {
                            "messages": st.session_state.messages
                        }
                    )

                    answer = response["messages"][-1].content

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                    st.write(answer)

        except Exception as e:

            st.error(f"An error occurred: {str(e)}")
