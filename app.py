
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
# PAGE CONFIG
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="Vijval AI",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# CUSTOM UI
# ==========================================

st.markdown("""
<style>

/* Main layout */
.block-container {
    max-width: 1050px;
    padding-top: 1.2rem;
    padding-bottom: 5rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    width: 250px !important;
    background-color: #17191f;
    border-right: 1px solid #30333b;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

/* Header */
.app-heading {
    font-size: 29px;
    font-weight: 750;
    letter-spacing: -1px;
    color: #f4f4f5;
    margin-bottom: 2px;
}

.app-subheading {
    color: #969ba8;
    font-size: 13px;
    margin-bottom: 20px;
}

/* Chat message base */

/* Chat message base */
div[data-testid="stChatMessage"] {
    padding: 12px 15px;
    margin-bottom: 12px;
    border-radius: 14px;
    gap: 10px;
    width: fit-content;
}

/* USER MESSAGE - RIGHT SIDE */
div[data-testid="stChatMessage"]:has(
    [data-testid="stChatMessageAvatarUser"]
) {
    flex-direction: row-reverse !important;
    margin-left: auto !important;
    margin-right: 0 !important;
    max-width: 75% !important;
    background-color: #303744;
    border: 1px solid #414957;
}

/* AI MESSAGE - LEFT SIDE */
div[data-testid="stChatMessage"]:has(
    [data-testid="stChatMessageAvatarAssistant"]
) {
    margin-left: 0 !important;
    margin-right: auto !important;
    max-width: 90% !important;
    background: transparent;
    border: none;
}


/* AI messages - LEFT */
div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) {
    margin-left: 0;
    margin-right: auto;
    max-width: 90%;
    background-color: transparent;
    border: none;
}

/* Message text */
div[data-testid="stChatMessage"] p {
    font-size: 15px;
    line-height: 1.7;
}

/* Chat input */
div[data-testid="stChatInput"] {
    border-radius: 14px;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    min-height: 40px;
}

/* Remove Streamlit branding and toolbar */
#MainMenu {
    visibility: hidden;
}

footer {
    display: none !important;
}

[data-testid="stToolbar"] {
    display: none !important;
}

[data-testid="stDeployButton"] {
    display: none !important;
}

/* Header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Dividers */
hr {
    margin: 12px 0;
    border-color: #30333b;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# API KEY
# ==========================================

api_key = (
    st.secrets["GROQ_API_KEY"]
    if "GROQ_API_KEY" in st.secrets
    else os.getenv("GROQ_API_KEY")
)

if not api_key:
    st.error("Groq API key not found. Configure GROQ_API_KEY.")
    st.stop()

# ==========================================
# LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3,
    api_key=api_key
)

# ==========================================
# EMBEDDINGS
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

    extension = uploaded_file.name.split(".")[-1].lower()

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=f".{extension}"
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:

        if extension == "pdf":
            loader = PyPDFLoader(temp_path)

        elif extension == "docx":
            loader = Docx2txtLoader(temp_path)

        elif extension in ["txt", "md"]:
            loader = TextLoader(temp_path, encoding="utf-8")

        elif extension == "csv":
            loader = CSVLoader(temp_path)

        else:
            raise ValueError("Unsupported file format")

        documents = loader.load()

        for doc in documents:
            doc.metadata["source"] = uploaded_file.name

        return documents

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ==========================================
# VECTOR DATABASE
# ==========================================

def create_vector_db(files):

    documents = []

    for file in files:
        documents.extend(load_document(file))

    if not documents:
        raise ValueError("No readable document content found.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    file_hash = hashlib.sha256()

    for file in files:
        file_hash.update(file.name.encode("utf-8"))
        file_hash.update(file.getvalue())

    collection_name = "docs_" + file_hash.hexdigest()[:20]

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory="./chroma_db"
    )

    return vector_db, len(chunks)

# ==========================================
# SESSION STATE + GREETING
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 Welcome to Vijval AI. I'm ready to help you. Ask me anything or upload a document to get started!"
        }
    ]

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("### 📂 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True
    )

    if uploaded_files:

        current_hash = hashlib.sha256()

        for file in uploaded_files:
            current_hash.update(file.name.encode("utf-8"))
            current_hash.update(file.getvalue())

        current_hash = current_hash.hexdigest()

        if st.session_state.file_hash != current_hash:

            with st.spinner("Processing documents..."):

                try:

                    vector_db, chunk_count = create_vector_db(
                        uploaded_files
                    )

                    st.session_state.vector_db = vector_db
                    st.session_state.file_hash = current_hash

                    st.success("Documents ready!")
                    st.caption(f"{chunk_count} text chunks processed.")

                except Exception as e:
                    st.error(f"Processing failed: {e}")

        else:
            st.success("Documents ready for questions.")

    else:
        st.session_state.vector_db = None
        st.session_state.file_hash = None

    st.divider()

    if st.button("🗑️ Clear conversation", use_container_width=True):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello again! 👋 How can I help you today?"
            }
        ]

        st.rerun()

# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="app-heading">Vijval AI 🤖</div>
<div class="app-subheading">
Your intelligent AI assistant
</div>
""", unsafe_allow_html=True)

# ==========================================
# RESPONSE GENERATOR
# ==========================================

def stream_response(query):

    context = ""
    vector_db = st.session_state.vector_db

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

    # Complete conversation history, excluding current query
    previous_messages = st.session_state.messages[:-1]

    chat_history = ""

    for message in previous_messages:
        chat_history += (
            f"{message['role']}: {message['content']}\n"
        )

    prompt = f"""
You are Vijval's intelligent AI assistant.

Use general knowledge and uploaded documents to answer questions.

INSTRUCTIONS:
- Give accurate and helpful answers.
- Use uploaded documents whenever relevant.
- If documents do not contain the answer, use general knowledge.
- Never invent information from uploaded documents.
- Mention document names when relevant.
- Remember details shared earlier in this conversation.
- Maintain conversation continuity.
- Answer naturally and clearly.

PREVIOUS CONVERSATION:
{chat_history}

UPLOADED DOCUMENT CONTEXT:
{context if context else "No documents uploaded."}

CURRENT QUESTION:
{query}

Provide your answer:
"""

    for chunk in llm.stream(prompt):

        if isinstance(chunk.content, str) and chunk.content:
            yield chunk.content

# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ==========================================
# CHAT INPUT
# ==========================================

query = st.chat_input("Message Vijval AI...")

if query:

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        try:

            response = st.write_stream(
                stream_response(query)
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

        except Exception as e:
            st.error(f"Something went wrong: {e}")

