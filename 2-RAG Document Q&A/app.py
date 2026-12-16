
import streamlit as st
import os
import time

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader

from dotenv import load_dotenv

load_dotenv()

## Load the GROQ API Key
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY is missing from your .env file.")
    st.stop()

## Initialize Groq LLM
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

## Prompt Template
prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.

    <context>
    {context}
    </context>

    Question: {input}

    Answer:
    """
)


## Create Vector Embeddings
def create_vector_embedding():

    if "vectors" not in st.session_state:

        ## Hugging Face Embedding Model
        st.session_state.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        ## Data Ingestion
        st.session_state.loader = PyPDFDirectoryLoader(
            "research_papers"
        )

        ## Document Loading
        st.session_state.docs = st.session_state.loader.load()

        if not st.session_state.docs:
            st.error("No PDF documents found in research_papers folder.")
            return False

        ## Text Splitting
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        st.session_state.final_documents = (
            st.session_state.text_splitter.split_documents(
                st.session_state.docs[:50]
            )
        )

        if not st.session_state.final_documents:
            st.error("No text chunks extracted from the documents.")
            return False

        ## Create FAISS Vector Database
        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents,
            st.session_state.embeddings
        )

    return True


## Streamlit UI
st.title("RAG Document Q&A With Groq")

user_prompt = st.text_input(
    "Enter your query from the research paper"
)


## Document Embedding Button
if st.button("Document Embedding"):

    with st.spinner("Creating document embeddings..."):

        if create_vector_embedding():
            st.success("Vector Database is ready")


## Question Answering
if user_prompt:

    if "vectors" not in st.session_state:

        st.warning("Please click the Document Embedding button first.")

    else:

        ## Create Document Chain
        document_chain = create_stuff_documents_chain(
            llm,
            prompt
        )

        ## Retriever
        retriever = st.session_state.vectors.as_retriever()

        ## Retrieval Chain
        retrieval_chain = create_retrieval_chain(
            retriever,
            document_chain
        )

        start = time.perf_counter()

        with st.spinner("Groq is generating your answer..."):

            response = retrieval_chain.invoke({
                "input": user_prompt
            })

        end = time.perf_counter()

        print(f"Response time: {end - start:.2f} seconds")

        ## Display Answer
        st.subheader("Answer")
        st.write(response["answer"])

        ## Document Similarity Search
        with st.expander("Document Similarity Search"):

            for i, doc in enumerate(response["context"]):

                st.write(f"Document {i + 1}")
                st.write(doc.page_content)
                st.write("------------------------")
