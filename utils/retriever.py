import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.retrievers import BM25Retriever
# from langchain.retrievers import EnsembleRetriever


DOC_INDEX_FILE = "doc_index.txt"
DATA_FOLDER = "data"


def get_current_docs():
    """Get list of current documents in data folder"""
    return sorted(os.listdir(DATA_FOLDER))


def documents_changed():
    """Check whether documents changed since last embedding"""
    
    current_docs = get_current_docs()

    if not os.path.exists(DOC_INDEX_FILE):
        return True

    with open(DOC_INDEX_FILE, "r") as f:
        old_docs = f.read().splitlines()

    return current_docs != old_docs


def save_doc_index():
    """Save document list used for embeddings"""

    docs = get_current_docs()

    with open(DOC_INDEX_FILE, "w") as f:
        for d in docs:
            f.write(d + "\n")


def build_vector_db(documents):

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )

    docs = splitter.split_documents(documents)

    # keyword retriever (BM25)
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 5

    # check if existing DB can be reused
    if os.path.exists("vector_db") and not documents_changed():

        print("Vector DB up-to-date. Loading existing DB...")

        vector_db = Chroma(
            persist_directory="vector_db",
            embedding_function=embeddings
        )

    else:

        print("Documents changed or DB missing. Rebuilding vector database...")

        vector_db = Chroma.from_documents(
            docs,
            embedding=embeddings,
            persist_directory="vector_db"
        )

        save_doc_index()

        print("Vector DB rebuilt successfully")

    # vector retriever
    vector_retriever = vector_db.as_retriever(search_kwargs={"k": 5})

    return vector_db, vector_retriever, bm25_retriever