import streamlit as st
from pathlib import Path
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from agents import run_agentic_rag

# ---------------- Paths ----------------
UPLOAD_DIR = Path("uploads")
VECTOR_DIR = Path("vector_index")
UPLOAD_DIR.mkdir(exist_ok=True)
VECTOR_DIR.mkdir(exist_ok=True)

# ---------------- Streamlit Config ----------------
st.set_page_config("Multi-Agent RAG System", layout="wide")
st.title("🤖 Multi-Agent RAG System")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    force_rebuild = st.checkbox("Force Rebuild Index")

# ---------------- Chat History ----------------
if "chat" not in st.session_state:
    st.session_state.chat = []

# ---------------- File Upload ----------------
uploaded_files = st.file_uploader(
    "Upload PDFs", type=["pdf"], accept_multiple_files=True
)

def save_files(files):
    paths = []
    for f in files:
        path = UPLOAD_DIR / f.name
        with open(path, "wb") as out:
            out.write(f.getvalue())
        paths.append(path)
    return paths

def load_docs(paths):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200
    )
    docs = []
    for path in paths:
        pages = PyPDFLoader(str(path)).load()
        for d in splitter.split_documents(pages):
            d.metadata["source"] = path.name
            docs.append(d)
    return docs

# ---------------- Embeddings ----------------
embedder = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004"
)

# ---------------- Safe Vector Reset ----------------
def reset_chroma_collection():
    try:
        db = Chroma(
            persist_directory=str(VECTOR_DIR),
            embedding_function=embedder
        )
        db.delete_collection()
        st.warning("Vector index cleared")
    except Exception:
        pass

if force_rebuild:
    reset_chroma_collection()

# ---------------- Load or Build Vector Index ----------------
if uploaded_files:
    paths = save_files(uploaded_files)
    documents = load_docs(paths)

    vectordb = Chroma.from_documents(
        documents,
        embedder,
        persist_directory=str(VECTOR_DIR)
    )
    vectordb.persist()
    st.success("Documents indexed successfully")
else:
    try:
        vectordb = Chroma(
            persist_directory=str(VECTOR_DIR),
            embedding_function=embedder
        )
    except Exception:
        vectordb = None

# ---------------- User Query ----------------
query = st.text_input("Enter your task")

if st.button("Run Agents"):
    if not vectordb:
        st.error("No documents indexed.")
        st.stop()

    answer, plan, validation, final_metrics, memory = run_agentic_rag(
        query, vectordb
    )

    st.session_state.chat.append({
        "query": query,
        "answer": answer,
        "metrics": final_metrics
    })

    # ---------------- Live Agent Execution ----------------
    st.markdown("## 🧠 Live Agent Execution")
    for step in memory:
        st.info(f"Attempt {step['Attempt']}")
        st.write("**Plan:**", step["Plan"])
        st.write("**Tool:**", step["Tool"])
        st.write("**Validator:**", step["Validation"])
        st.write("**Metrics:**", step["Metrics"])

    # ---------------- Final Output ----------------
    st.markdown("## ✅ Final Answer")
    st.write(answer)

    st.markdown("## 📊 Final Validated Evaluation")
    st.json(final_metrics)

# ---------------- Chat History ----------------
st.markdown("## 💬 Chat History")
for chat in reversed(st.session_state.chat):
    st.markdown(f"**You:** {chat['query']}")
    st.markdown(f"**AI:** {chat['answer']}")
    st.markdown("**Metrics:**")
    st.json(chat["metrics"])
