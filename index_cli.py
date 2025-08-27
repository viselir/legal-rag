# index_cli.py
from config import load_env, load_documents, INDEX_DIR
from embeddings import make_embeddings
from vectorstore import build_and_save

def main():
    load_env()
    print("Loading chunks ...")
    docs = load_documents()
    print(f"Total chunks: {len(docs)}")
    print("Embedding & building FAISS index ...")

    try:
        _, dt = build_and_save(
            docs=docs,
            embeddings=make_embeddings(),
            index_dir=INDEX_DIR,
            overwrite=True,
        )
    except Exception as e:
        msg = str(e)
        if "429" in msg or "ResourceExhausted" in msg or "quota" in msg.lower():
            raise SystemExit(
                "❌ חרגת ממכסת הבקשות/קצב (HTTP 429) לאמבדינג של Gemini.\n"
                "המתן דקה-שתיים ונסה שוב, או בדוק את מגבלת ה-Quota ב-Google AI Studio."
            )
        raise

    print(f"✅ Done. Saved FAISS index to: {INDEX_DIR}")
    print(f"Build time: {dt:.1f}s | Vectors: {len(docs)}")

if __name__ == "__main__":
    main()
