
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

# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

st.set_page_config(
    page_title="Vijval AI",
    page_icon="🤖",
    layout="wide"
)

# ==================================================
# 2. CUSTOM UI
# ==================================================

st.markdown("""
<style>

/* Main layout */
.block-container {
    max-width: 1100px;
    padding-top: 1.5rem;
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
    margin-bottom: 25px;
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    padding: 12px 15px;
    margin-bottom: 12px;
    border-radius: 14px;
    gap: 10px;
    width: fit-content;
}

/* User - right side */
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

/* Assistant - left side */
div[data-testid="stChatMessage"]:has(
    [data-testid="stChatMessageAvatarAssistant"]
) {
    margin-left: 0 !important;
    margin-right: auto !important;
    max-width: 90% !important;
    background: transparent;
    border: none;
}

/* Message text */
div[data-testid="stChatMessage"] p {
    font-size: 15px;
    line-height: 1.7;
}

/* Input */
div[data-testid="stChatInput"] {
    border-radius: 14px;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    min-height: 40px;
}

/* Hide Streamlit branding */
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

# ==================================================
# 3. API KEY
# ==================================================

try:
    api_key = (
        st.secrets.get("GROQ_API_KEY")
        or os.getenv("GROQ_API_KEY")
    )
except Exception:
    api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found. Configure GROQ_API_KEY.")
    st.stop()

# ==================================================
# 4. LANGUAGE MODEL
# ==================================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3,
    api_key=api_key
)

# ==================================================
# 5. EMBEDDINGS
# ==================================================

@st.cache_resource
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = get_embeddings()

# ==================================================
# 6. DOCUMENT LOADER
# ==================================================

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
            loader = TextLoader(
                temp_path,
                encoding="utf-8"
            )

        elif extension == "csv":
            loader = CSVLoader(temp_path)

        else:
            raise ValueError("Unsupported file format.")

        documents = loader.load()

        for doc in documents:
            doc.metadata["source"] = uploaded_file.name

        # PDF page count is the number of loaded pages
        return documents

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)

# ==================================================
# 7. CREATE DOCUMENT DATABASE
# ==================================================

def create_vector_db(files):

    documents = []

    for file in files:
        loaded = load_document(file)
        documents.extend(loaded)

    if not documents:
        raise ValueError("No readable document content found.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    # Unique database collection for uploaded files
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

    return vector_db, chunks, len(documents)

# ==================================================
# 8. SESSION STATE
# ==================================================

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 Welcome to Vijval AI. "
                "I'm ready to help you. Ask me anything "
                "or upload a document to get started!"
            )
        }
    ]

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = []

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None

if "document_info" not in st.session_state:
    st.session_state.document_info = []

# ==================================================
# 9. SIDEBAR
# ==================================================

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

            with st.spinner("Reading and processing documents..."):

                try:

                    vector_db, chunks, page_count = create_vector_db(
                        uploaded_files
                    )

                    st.session_state.vector_db = vector_db
                    st.session_state.document_chunks = chunks
                    st.session_state.file_hash = current_hash

                    st.session_state.document_info = [
                        {
                            "name": file.name,
                            "size": len(file.getvalue())
                        }
                        for file in uploaded_files
                    ]

                    st.success("Documents ready for questions.")

                    st.caption(
                        f"{page_count} pages/sections loaded · "
                        f"{len(chunks)} text chunks created"
                    )

                except Exception as e:

                    st.error(
                        f"Document processing failed: {str(e)}"
                    )

        else:

            st.success("Documents ready for questions.")

            st.caption(
                f"{len(st.session_state.document_chunks)} "
                "text chunks available"
            )

    else:

        st.session_state.vector_db = None
        st.session_state.document_chunks = []
        st.session_state.file_hash = None
        st.session_state.document_info = []

    st.divider()

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello again! 👋 "
                    "How can I help you today?"
                )
            }
        ]

        st.rerun()

# ==================================================
# 10. HEADER
# ==================================================

st.markdown("""
<div class="app-heading">Vijval AI 🤖</div>
<div class="app-subheading">
Your intelligent AI assistant
</div>
""", unsafe_allow_html=True)

# ==================================================
# 11. EXTRACT MODEL TEXT
# ==================================================

def extract_text(chunk):

    content = getattr(chunk, "content", None)

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict):

                if block.get("type") == "text":
                    text_parts.append(
                        block.get("text", "")
                    )

        return "".join(text_parts)

    return ""

# ==================================================
# 12. DOCUMENT RETRIEVAL
# ==================================================

def get_document_context(query):

    chunks = st.session_state.document_chunks

    if not chunks:
        return ""

    # For smaller document collections, include every chunk.
    # This avoids missing information from later PDF pages.
    if len(chunks) <= 40:

        selected_chunks = chunks

    else:

        # For larger collections, retrieve more relevant chunks.
        selected_chunks = (
            st.session_state.vector_db.similarity_search(
                query,
                k=15
            )
        )

    context = ""

    for index, doc in enumerate(selected_chunks):

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get("page")

        if isinstance(page, int):
            page_info = f"Page {page + 1}"
        else:
            page_info = "Page not specified"

        context += f"""
DOCUMENT SECTION {index + 1}
Source: {source}
Location: {page_info}

CONTENT:
{doc.page_content}

--------------------------------
"""

    return context

# ==================================================
# 13. GENERATE AI RESPONSE
# ==================================================

def stream_response(query):

    # Retrieve document information
    context = get_document_context(query)

    # Previous conversation, excluding current question
    previous_messages = st.session_state.messages[:-1]

    chat_history = ""

    for message in previous_messages:

        chat_history += (
            f"{message['role']}: "
            f"{message['content']}\n"
        )

    prompt = f"""
You are Vijval's intelligent AI assistant.

You can answer using:
1. Uploaded documents.
2. General knowledge.
3. Previous conversation.

IMPORTANT DOCUMENT INSTRUCTIONS:

- Read the complete supplied document context.
- Check all available document sections before answering.
- Do not assume that later pages are missing.
- When asked about a specific step, search all supplied sections.
- Give the exact information supported by the documents.
- Mention the source filename and page number when possible.
- If the requested information is genuinely absent, say so.
- Never invent missing steps or document content.

CONVERSATION INSTRUCTIONS:

- Remember details shared earlier in this conversation.
- Maintain conversational continuity.
- Answer naturally and clearly.
- Avoid unnecessarily repeating previous answers.

PREVIOUS CONVERSATION:
{chat_history if chat_history else "No previous conversation."}

COMPLETE AVAILABLE DOCUMENT CONTEXT:
{context if context else "No documents uploaded."}

CURRENT QUESTION:
{query}

Provide a helpful and accurate answer:
"""

    for chunk in llm.stream(prompt):

        text = extract_text(chunk)

        if text:
            yield text

# ==================================================
# 14. DISPLAY CHAT HISTORY
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ==================================================
# 15. CHAT INPUT
# ==================================================

query = st.chat_input("Message Vijval AI...")

if query:

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    # Display user on right
    with st.chat_message("user"):
        st.markdown(query)

    # Display assistant on left
    with st.chat_message("assistant"):

        response_placeholder = st.empty()

        try:

            full_response = ""

            # Stream and display response
            for text_chunk in stream_response(query):

                full_response += text_chunk

                response_placeholder.markdown(
                    full_response + "▌"
                )

            if not full_response.strip():

                full_response = (
                    "I couldn't generate a response. "
                    "Please try again."
                )

            response_placeholder.markdown(full_response)

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response
            })

        except Exception as e:

            error_message = (
                f"Sorry, something went wrong: {str(e)}"
            )

            response_placeholder.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })
