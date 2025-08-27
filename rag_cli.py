# rag_cli.py
import sys, re, json, argparse
from textwrap import dedent
from pathlib import Path
from google import genai

from config import load_env, INDEX_DIR, DEFAULT_MODEL
from embeddings import make_embeddings
from vectorstore import load_index as load_faiss_index
from retriever import make_combined_retriever
from memory import ChatMemory

# ---------- helpers ----------
def is_quota_error(e: Exception) -> bool:
    msg = str(e)
    return "429" in msg or "ResourceExhausted" in msg or "quota" in msg.lower()

SYSTEM_RULES = dedent("""
Answer strictly based on the provided context. If the context is insufficient, say so briefly.
Do not include a sources list in your answer; it will be printed separately.
Be concise and precise.
""").strip()

def build_prompt(context: str, question: str) -> str:
    return dedent(f"""
    {SYSTEM_RULES}

    ---
    Context:
    \"\"\"
    {context}
    \"\"\"

    Question:
    {question}

    Answer:
    """).strip()

def rewrite_question_standalone(client: genai.Client, question: str, memory: ChatMemory, model: str) -> str:
    rules = ("You are a question rewriter for a legal RAG system. Using the recent conversation "
             "and the current question, output a SINGLE standalone English question. No explanations.")
    prompt = f"System: {rules}\n\n[Recent conversation]\n{memory.to_text() or '(no history)'}\n\n[Current question]\n{question}\n\n[Rewritten standalone question]\n"
    try:
        resp = client.models.generate_content(model=model, contents=prompt)
        txt = getattr(resp, "text", "").strip()
        return txt or question
    except Exception as e:
        if is_quota_error(e):
            print("Quota exceeded during rewrite; proceeding with the original question.", file=sys.stderr)
            return question
        raise

def _clean_title(s: str) -> str:
    return re.sub(r'\s*\d+\s*$', '', (s or '').strip())

def format_sources(matched_docs):
    lines = []
    for d in matched_docs:
        m = d.metadata or {}
        sec = (m.get("section") or "").strip()
        sec_t = (m.get("section_title") or "").strip()
        art = (m.get("article_number") or "").strip()
        art_t = _clean_title(m.get("article_title") or "")
        parts = []
        if sec and sec_t: parts.append(f"Section {sec} — {sec_t}")
        elif sec_t:       parts.append(f"Section — {sec_t}")
        elif sec:         parts.append(f"Section {sec}")
        if art and art_t: parts.append(f"Article {art} — {art_t}")
        elif art_t:       parts.append(f"Article — {art_t}")
        elif art:         parts.append(f"Article {art}")
        if not parts and m.get("type"): parts.append(f"type={m['type']}")
        if parts: lines.append(" • " + " | ".join(parts))
    return "\n".join(lines)

def format_sources_basic(matched_docs):
    lines, seen = [], set()
    for d in matched_docs:
        m = d.metadata or {}
        src = m.get("source") or m.get("file_path") or m.get("path")
        pg  = m.get("page")
        if not src: continue
        name = Path(src).name
        line = f" • {name} p.{pg+1}" if isinstance(pg, int) else f" • {name}"
        if line not in seen:
            lines.append(line); seen.add(line)
    return "\n".join(lines)

def print_debug(retriever, matched_docs):
    get_dbg = getattr(retriever, "get_last_debug", None)
    if not callable(get_dbg):
        return
    try:
        dbg = get_dbg()
    except (AttributeError, NotImplementedError):
        return
    print("\n=== Metadata Filter Debug ===\n")
    try:
        print(json.dumps(dbg, ensure_ascii=False, indent=2))
    except (TypeError, ValueError):
        print(dbg)
    print("\n=== Matched Documents (raw metadata) ===\n")
    for i, d in enumerate(matched_docs):
        m = d.metadata or {}
        print(
            f"[{i}]",
            f"type={m.get('type')}",
            f"section={m.get('section')}",
            f"section_title={m.get('section_title')}",
            f"article_number={m.get('article_number')}",
            f"article_title={m.get('article_title')}",
            sep=" | ",
        )

def answer_once(retriever, client, user_q: str, rq: str, model: str, debug: bool, faiss_index):
    matched_docs = retriever.get_relevant_documents(rq)
    context = "\n\n---\n\n".join(d.page_content.strip() for d in matched_docs)
    prompt = build_prompt(context, user_q)
    try:
        resp = client.models.generate_content(model=model, contents=prompt)
        answer = getattr(resp, "text", str(resp)).strip()
    except Exception as e:
        print("\n=== Answer ===\n")
        if is_quota_error(e):
            print("Quota exceeded while generating the answer. Please wait and try again.", file=sys.stderr)
            print("\n=== Sources ===\n")
            print("(skipped due to quota)")
            return ""
        raise

    print("\n=== Answer ===\n")
    print(answer)

    src_text = (format_sources(matched_docs) or "").strip()
    if not re.search(r'\w', src_text) and faiss_index is not None:
        base_ret = faiss_index.as_retriever(search_kwargs={"k": 5})
        raw = (base_ret.invoke(rq) if hasattr(base_ret, "invoke") else base_ret.get_relevant_documents(rq))
        src_text = format_sources_basic(raw).strip()

    print("\n=== Sources ===\n")
    print(src_text or " • (no sources)")

    if debug:
        print_debug(retriever, matched_docs)
    return answer

# ---------- REPL ----------
def main():
    load_env()
    emb = make_embeddings()
    faiss_index = load_faiss_index(INDEX_DIR, embeddings=emb)

    ap = argparse.ArgumentParser(description="RAG REPL (Self-Query/MMR + Compression)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--debug-meta", action="store_true")
    args = ap.parse_args()

    retriever = make_combined_retriever(
        faiss_index,
        llm_model=args.model,
        k=8,
        fetch_k=40,
        lambda_mult=0.6,
        similarity_threshold=0.30,
        use_embeddings_filter=True,
    )
    client = genai.Client()
    memory = ChatMemory(window_size=6)

    print(f"RAG REPL — model: {args.model}")
    print("Type your question. 'exit' to quit.\n")

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not line: continue
        if line.lower() in {"exit", "quit", ":q"}: break

        try:
            memory.add_user(line)
            rq = rewrite_question_standalone(client, line, memory, model=args.model)
            ans = answer_once(
                retriever, client, line,
                rq=rq, model=args.model,
                debug=args.debug_meta,
                faiss_index=faiss_index,
            )
            if ans:
                memory.add_assistant(ans)
            print()
        except Exception as e:
            print(f"[error] {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
