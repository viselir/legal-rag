# vectorstore.py
import time
import shutil
from pathlib import Path
from typing import Tuple, Any
from langchain_community.vectorstores import FAISS

def build_and_save(docs, embeddings, index_dir: Path, overwrite: bool = True) -> Tuple[Any, float]:
    index_dir = Path(index_dir)
    if overwrite and index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(str(index_dir))
    dt = time.time() - t0
    return vs, dt

def load_index(index_dir: Path, embeddings):
    return FAISS.load_local(
        str(index_dir),
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )
