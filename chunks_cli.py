# chunks_cli.py
from config import load_documents

def main():
    docs = load_documents()
    print(f"Total chunks: {len(docs)}")

    for i, d in enumerate(docs[:5]):
        meta = d.metadata
        label = []
        if meta.get("section"):
            label.append(f"Section {meta['section']}: {meta.get('section_title','')}")
        if meta.get("type") == "article":
            label.append(f"Article {meta['article_number']} – {meta['article_title']}")
        if meta.get("type") == "annex":
            label.append(f"Annex {meta['annex']} – {meta['annex_title']}")
        label.append(f"chunk_id={meta.get('chunk_id')}")
        print(f"\n=== Chunk {i} | " + " | ".join(label))
        print(d.page_content[:400].strip(), "...")
    print("\nOK.")

if __name__ == "__main__":
    main()
