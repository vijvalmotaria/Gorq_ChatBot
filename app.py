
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

# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="Vijval's RAG ChatBot",
    page_icon="🤖",
    layout="wide"
)

st.title("Vijval's Kumar ChatBot 🤖")
st.markdown(
    "My Intelligent QnA Bot with LangChain, Groq and RAG!"
)

# ==========================================
# API KEY
# ==========================================

api_key = (
    st.secrets["GROQ_API_KEY"]
    if "GROQ_API_KEY" in st.secrets
    else os.getenv("GROQ_API_KEY")
)

if not api_key:
    st.error("Groq API key not found. Please configure GROQ_API_KEY.")
    st.stop()

# ==========================================
# GROQ LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3,
    api_key=api_key
)

# ==========================================
# HUGGINGFACE EMBEDDINGS
# ==========================================

@st.cache_resource
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = get_embeddings()

# ==========================================
# DOCUMENT LOADER
# ==========================================

def load_document(uploaded_file):

    file_extension = uploaded_file.name.split(".")[-1].lower()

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

        for doc in documents:

            doc.metadata["source"] = uploaded_file.name

        return documents

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# ==========================================
# TEXT SPLITTER
# ==========================================

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# ==========================================
# CHROMADB VECTOR DATABASE
# ==========================================

def create_vector_db(uploaded_files):

    all_documents = []

    for uploaded_file in uploaded_files:

        documents = load_document(uploaded_file)

        all_documents.extend(documents)

    if not all_documents:
        raise ValueError("No readable content found in uploaded documents.")

    chunks = split_documents(all_documents)

    # Generate collection name using uploaded file contents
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


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []

if "vector_db" not in st.session_state:

    st.session_state.vector_db = None

if "file_hash" not in st.session_state:

    st.session_state.file_hash = None


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ ChatBot Settings")

st.sidebar.subheader("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt", "md", "csv"],
    accept_multiple_files=True
)

# ==========================================
# PROCESS UPLOADED DOCUMENTS
# ==========================================

if uploaded_files:

    current_hash = hashlib.sha256()

    for file in uploaded_files:

        current_hash.update(file.name.encode("utf-8"))
        current_hash.update(file.getvalue())

    current_hash = current_hash.hexdigest()

    if st.session_state.file_hash != current_hash:

        with st.spinner("Processing documents and creating embeddings..."):

            try:

                vector_db, chunk_count = create_vector_db(
                    uploaded_files
                )

                st.session_state.vector_db = vector_db

                st.session_state.file_hash = current_hash

                st.sidebar.success(
                    f"Successfully processed {len(uploaded_files)} files!"
                )

                st.sidebar.info(
                    f"Total chunks created: {chunk_count}"
                )

            except Exception as e:

                st.sidebar.error(
                    f"Document processing error: {e}"
                )

    else:

        st.sidebar.success("Documents are ready for questions!")

else:

    st.session_state.vector_db = None
    st.session_state.file_hash = None


# ==========================================
# CLEAR CHAT
# ==========================================

if st.sidebar.button("🗑️ Clear Chat", use_container_width=True):

    st.session_state.messages = []

    st.rerun()


# ==========================================
# CHAT MEMORY + RAG RESPONSE
# ==========================================

def stream_response(query):

    context = ""

    vector_db = st.session_state.vector_db

    # --------------------------------------
    # DOCUMENT RETRIEVAL
    # --------------------------------------

    if vector_db is not None:

        retrieved_docs = vector_db.similarity_search(
            query,
            k=4
        )

        for i, doc in enumerate(retrieved_docs):

            source = doc.metadata.get("source", "Unknown")

            page = doc.metadata.get("page")

            location = (
                f", Page {page + 1}"
                if isinstance(page, int)
                else ""
            )

            context += f"""
Document {i + 1}
Source: {source}{location}

Content:
{doc.page_content}

"""

    # --------------------------------------
    # CONVERSATION MEMORY
    # --------------------------------------

    # Previous 10 messages, excluding current question
    previous_messages = st.session_state.messages[-11:-1]

    chat_history = ""

    for message in previous_messages:

        chat_history += f"""
{message['role']}: {message['content']}

"""

    # --------------------------------------
    # COMBINE RAG + MEMORY + LLM KNOWLEDGE
    # --------------------------------------

    prompt = f"""
You are Vijval's intelligent AI chatbot.

You have three knowledge sources:

1. Your general LLM knowledge.
2. Uploaded document context.
3. Previous conversation history.

INSTRUCTIONS:

- Answer questions accurately and clearly.
- Use uploaded document context whenever relevant.
- If the uploaded document does not contain the answer,
  answer using your general knowledge.
- Never invent information and claim it came from a document.
- Mention the document name when using document information.
- Understand follow-up questions using previous conversation.
- Maintain conversational continuity.
- If document information contradicts general knowledge,
  clearly explain the difference.
- Do not unnecessarily repeat previous answers.

PREVIOUS CONVERSATION:

{chat_history if chat_history else "No previous conversation."}

UPLOADED DOCUMENT CONTEXT:

{context if context else "No documents have been uploaded."}

CURRENT USER QUESTION:

{query}

Provide a helpful answer:
"""

    # --------------------------------------
    # STREAMING RESPONSE
    # --------------------------------------

    for chunk in llm.stream(prompt):

        if isinstance(chunk.content, str):

            if chunk.content:

                yield chunk.content


# ==========================================
# DISPLAY PREVIOUS CHAT MESSAGES
# ==========================================

for message in st.session_state.messages:

    role = message["role"]

    if role == "ai":
        role = "assistant"

    with st.chat_message(role):

        st.markdown(message["content"])


# ==========================================
# CHAT INPUT + TYPING EFFECT
# ==========================================

query = st.chat_input("Ask Anything..!")

if query:

    # Display user question

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):

        st.markdown(query)

    # Generate assistant answer with streaming

    with st.chat_message("assistant"):

        try:

            response = st.write_stream(
                stream_response(query)
            )

            # Save response in conversation memory

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response
                }
            )

        except Exception as e:

            st.error(f"Something went wrong: {e}")

