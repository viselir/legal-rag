# vectorstore.py
from typing import List
from pathlib import Path
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from server.embeddings import make_embeddings
from server.config import INDEX_DIR

def build_faiss_index(docs: List[Document], persist_dir: Path = INDEX_DIR) -> FAISS:
    persist_dir.mkdir(parents=True, exist_ok=True)
    emb = make_embeddings()
    vs = FAISS.from_documents(docs, emb)
    vs.save_local(str(persist_dir))
    return vs

def load_faiss_index(persist_dir: Path = INDEX_DIR) -> FAISS:
    emb = make_embeddings()
    return FAISS.load_local(str(persist_dir), emb, allow_dangerous_deserialization=True)
