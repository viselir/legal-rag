# index_cli.py
import time
from server.config import load_env, load_documents, INDEX_DIR


def main():
    load_env()
    print("Loading chunks ...")
    docs = load_documents()
    print(f"Total chunks: {len(docs)}")

    t0 = time.time()
    print("Embedding & building FAISS index ...")
    dt = time.time() - t0

    print(f"✅ Done. Saved FAISS index to: {INDEX_DIR}")
    print(f"Build time: {dt:.1f}s | Vectors: {len(docs)}")

if __name__ == "__main__":
    main()
