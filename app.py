
import os
import hashlib
import tempfile
import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader
)

load_dotenv()

# ---------------------------------
# STREAMLIT CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Vijval's RAG ChatBot",
    page_icon="🤖",
    layout="wide"
)

st.title("Vijval's Kumar ChatBot 🤖")
st.markdown(
    "My QnA Bot with LangChain, Groq and RAG!"
)

# ---------------------------------
# LLM CONFIGURATION
# ---------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3,
    api_key=os.getenv("GROQ_API_KEY")
)

# ---------------------------------
# EMBEDDING MODEL
# ---------------------------------

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = get_embeddings()

# ---------------------------------
# DOCUMENT LOADER
# ---------------------------------

def load_document(uploaded_file):

    file_extension = uploaded_file.name.split(".")[-1].lower()

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=f".{file_extension}"
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:

        if file_extension == "pdf":
            loader = PyPDFLoader(temp_path)

        elif file_extension == "docx":
            loader = Docx2txtLoader(temp_path)

        elif file_extension in ["txt", "md"]:
            loader = TextLoader(
                temp_path,
                encoding="utf-8"
            )

        elif file_extension == "csv":
            loader = CSVLoader(temp_path)

        else:
            raise ValueError(
                f"Unsupported file format: {file_extension}"
            )

        documents = loader.load()

        # Store original filename in metadata
        for doc in documents:
            doc.metadata["source"] = uploaded_file.name

        return documents

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ---------------------------------
# SPLIT DOCUMENTS
# ---------------------------------

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# ---------------------------------
# CREATE VECTOR DATABASE
# ---------------------------------

def create_vector_db(uploaded_files):

    all_documents = []

    for uploaded_file in uploaded_files:

        documents = load_document(uploaded_file)

        all_documents.extend(documents)

    if not all_documents:
        raise ValueError("No readable content found in uploaded files.")

    chunks = split_documents(all_documents)

    # Generate a unique collection name for these documents
    file_hash = hashlib.sha256()

    for uploaded_file in uploaded_files:
        file_hash.update(uploaded_file.name.encode("utf-8"))
        file_hash.update(uploaded_file.getvalue())

    collection_name = "docs_" + file_hash.hexdigest()[:20]

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory="./chroma_db"
    )

    return vector_db, len(chunks)


# ---------------------------------
# DOCUMENT UPLOAD UI
# ---------------------------------

st.sidebar.header("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt", "md", "csv"],
    accept_multiple_files=True
)

if uploaded_files:

    # Detect whether the uploaded files have changed
    current_hash = hashlib.sha256()

    for file in uploaded_files:
        current_hash.update(file.name.encode("utf-8"))
        current_hash.update(file.getvalue())

    current_hash = current_hash.hexdigest()

    if st.session_state.get("file_hash") != current_hash:

        with st.spinner("Processing documents and creating embeddings..."):

            try:
                vector_db, chunk_count = create_vector_db(
                    uploaded_files
                )

                st.session_state.vector_db = vector_db
                st.session_state.file_hash = current_hash

                st.sidebar.success(
                    f"Documents processed successfully! "
                    f"{chunk_count} chunks stored in ChromaDB."
                )

            except Exception as e:
                st.sidebar.error(f"Document processing failed: {e}")

    else:
        st.sidebar.success("Documents are ready for questions!")

else:

    st.session_state.vector_db = None
    st.session_state.file_hash = None

    st.sidebar.info("Upload a document to enable RAG.")

# ---------------------------------
# CHAT HISTORY
# ---------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------
# RAG + GENERAL LLM RESPONSE
# ---------------------------------

def get_response(query):

    context = ""

    vector_db = st.session_state.get("vector_db")

    # Retrieve relevant document chunks if available
    if vector_db is not None:

        retrieved_docs = vector_db.similarity_search(
            query,
            k=4
        )

        for i, doc in enumerate(retrieved_docs):

            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page")

            location = f", Page {page + 1}" if isinstance(page, int) else ""

            context += (
                f"\n[Document {i + 1}: {source}{location}]\n"
                f"{doc.page_content}\n"
            )

    # Include recent conversation history
    chat_history = ""

    for message in st.session_state.messages[-6:]:
        chat_history += (
            f"{message['role']}: {message['content']}\n"
        )

    # RAG prompt
    prompt = f"""
You are Vijval's intelligent AI chatbot.

Answer the user's question using BOTH:
1. Your general knowledge as an LLM.
2. The uploaded document context, when relevant.

INSTRUCTIONS:

- If the uploaded documents contain relevant information,
  use that information in your answer.
- If the documents do not contain the answer, use your
  general knowledge.
- Never invent information and present it as coming from
  the uploaded document.
- If the document and general knowledge contradict each other,
  clearly explain the difference.
- Give clear, accurate and well-structured answers.
- Mention the document name when using document information.

UPLOADED DOCUMENT CONTEXT:
{context if context else "No documents have been uploaded."}

CONVERSATION HISTORY:
{chat_history}

USER QUESTION:
{query}

Provide the answer:
"""

    response = llm.invoke(prompt)

    return response.content


# ---------------------------------
# CHAT INPUT
# ---------------------------------

query = st.chat_input("Ask Anything..!")

if query:

    # Display user message
    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    with st.chat_message("user"):
        st.markdown(query)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                response = get_response(query)

                st.markdown(response)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response
                    }
                )

            except Exception as e:

                st.error(f"Error: {e}")
