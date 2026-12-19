"""
RAG Tool: retrieves relevant chunks from internal documents (e.g. quarterly
business reviews, campaign postmortems, product notes) stored in
data/internal_docs/*.md or *.txt.

Reuses your existing pattern: local embeddings + FAISS, no cloud calls.
Uses Ollama's embedding endpoint (nomic-embed-text or similar) to keep
everything local, matching your existing Exam Prep System stack.

Setup:
  ollama pull nomic-embed-text
  python tools/rag_tool.py --build   # builds the FAISS index once
"""

import os
import glob
import argparse
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

DOCS_DIR = "data/internal_docs"
INDEX_DIR = "data/faiss_internal_docs"
EMBED_MODEL = "nomic-embed-text"

_vectorstore_cache = None


def build_index():
    os.makedirs(DOCS_DIR, exist_ok=True)
    paths = glob.glob(os.path.join(DOCS_DIR, "*.md")) + glob.glob(os.path.join(DOCS_DIR, "*.txt"))
    if not paths:
        print(f"No documents found in {DOCS_DIR}. Add .md/.txt files first.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    docs = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            text = f.read()
        for chunk in splitter.split_text(text):
            docs.append(Document(page_content=chunk, metadata={"source": os.path.basename(p)}))

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(INDEX_DIR)
    print(f"Indexed {len(docs)} chunks from {len(paths)} documents into {INDEX_DIR}")


def _load_vectorstore():
    global _vectorstore_cache
    if _vectorstore_cache is None:
        embeddings = OllamaEmbeddings(model=EMBED_MODEL)
        _vectorstore_cache = FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
    return _vectorstore_cache


@tool("internal_docs_search")
def internal_docs_search(query: str) -> str:
    """
    Search internal company documents (quarterly reviews, campaign
    postmortems, product notes) for context relevant to the question.
    Use this before web_search when the question might be answered by
    internal knowledge (e.g. "did we already investigate this?").

    Args:
        query: Natural language question or topic to search internal docs for.
    """
    if not os.path.exists(INDEX_DIR):
        return "No internal document index found. Run `python tools/rag_tool.py --build` first."

    try:
        vs = _load_vectorstore()
        results = vs.similarity_search(query, k=4)
    except Exception as e:
        return f"ERROR searching internal docs: {e}"

    if not results:
        return "No relevant internal documents found."

    formatted = []
    for r in results:
        src = r.metadata.get("source", "unknown")
        formatted.append(f"[{src}]\n{r.page_content.strip()}")
    return "\n\n---\n\n".join(formatted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build the FAISS index from data/internal_docs")
    args = parser.parse_args()
    if args.build:
        build_index()
