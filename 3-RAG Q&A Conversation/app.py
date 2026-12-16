
## RAG Q&A Conversation With PDF Including Chat History

import streamlit as st
import os

from dotenv import load_dotenv

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain
)

from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.documents import Document

load_dotenv()

# Hugging Face Embeddings
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="Qwen/Qwen3-Embedding-0.6B",
        encode_kwargs={"normalize_embeddings": True}
    )

embeddings = get_embeddings()

## Set up Streamlit
st.title("Conversational RAG With PDF Uploads and Chat History")

st.write("Upload PDF documents and chat with their content.")


## Input the Groq API Key
api_key = st.text_input(
    "Enter your Groq API Key:",
    type="password",
    placeholder="gsk_..."
)


## Check if Groq API key is provided
if api_key:

    llm = ChatGroq(
        api_key=api_key,
        model="openai/gpt-oss-20b",
        temperature=0.3
    )

    ## Chat interface
    session_id = st.text_input(
        "Session ID",
        value="default_session"
    )

    ## Statefully manage chat history
    if "store" not in st.session_state:
        st.session_state.store = {}

    
    ## Upload PDF files
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True
    )

    ## Process uploaded PDFs
    if uploaded_files:

        documents = []

        for uploaded_file in uploaded_files:

            temppdf = f"./{uploaded_file.name}"

            with open(temppdf, "wb") as file:
                file.write(uploaded_file.getvalue())

            file_name = uploaded_file.name

            ## Load PDF documents
            reader = PdfReader(temppdf)

        docs = [
            Document(
                page_content=page.extract_text() or "",
                metadata={
                    "source": temppdf,
                    "page": page_number
                }
            )
            for page_number, page in enumerate(reader.pages)
        ]

        documents.extend(docs)

        st.success(f"Successfully loaded {len(documents)} PDF pages.")

    
        ## Split and create embeddings for the documents

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        splits = text_splitter.split_documents(documents)

        ## Create Chroma Vector Store
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings
        )

        ## Create Retriever
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )

        ## Contextualize Question Prompt
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )

        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        ## Create History-Aware Retriever
        history_aware_retriever = create_history_aware_retriever(
            llm,
            retriever,
            contextualize_q_prompt
        )

    
        ## Answer Question

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
        )

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        ## Create Question Answer Chain
        question_answer_chain = create_stuff_documents_chain(
            llm,
            qa_prompt
        )

        ## Create RAG Chain
        rag_chain = create_retrieval_chain(
            history_aware_retriever,
            question_answer_chain
        )

        ## Get Session History
        def get_session_history(session: str) -> BaseChatMessageHistory:

            if session not in st.session_state.store:
                st.session_state.store[session] = InMemoryChatMessageHistory()

            return st.session_state.store[session]

        ## Create Conversational RAG Chain
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        ## User Question
        user_input = st.chat_input("Ask a question about your PDF...")

        if user_input:
            with st.chat_message("user"):
                st.write(user_input)

            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={
                    "configurable": {
                        "session_id": session_id
                    }
                }
            )

            with st.chat_message("assistant"):
                st.write(response["answer"])

else:
    st.warning("Please enter the Groq API Key")
