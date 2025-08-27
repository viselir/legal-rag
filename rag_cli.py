# rag_cli.py
import sys
import re
import json
import argparse
from dataclasses import dataclass, field
from typing import List
from textwrap import dedent
from google import genai
from pathlib import Path
from config import load_env, INDEX_DIR, DEFAULT_MODEL
from vectorstore import load_faiss_index
from retriever import make_combined_retriever


# ----------------------------
# Conversation memory (minimal)
# ----------------------------

@dataclass
class ChatTurn:
    role: str            # "user" | "assistant"
    content: str


@dataclass
class ChatMemory:
    window_size: int = 6
    turns: List[ChatTurn] = field(default_factory=list)

    def add_user(self, text: str) -> None:
        self.turns.append(ChatTurn("user", text))
        self._trim()

    def add_assistant(self, text: str) -> None:
        self.turns.append(ChatTurn("assistant", text))
        self._trim()

    def _trim(self) -> None:
        if len(self.turns) > self.window_size:
            self.turns = self.turns[-self.window_size:]

    def to_text(self) -> str:
        lines = []
        for t in self.turns:
            who = "User" if t.role == "user" else "Assistant"
            lines.append(f"{who}: {t.content.strip()}")
        return "\n".join(lines).strip()


def rewrite_question_standalone(
    client: genai.Client,
    question: str,
    memory: ChatMemory,
    model: str,
) -> str:
    """Rewrite current question into a standalone question using recent conversation."""
    sys_rules = (
        "You are a question rewriter for a legal RAG system. "
        "Given the recent conversation (may be short) and the user's current question, "
        "produce a SINGLE standalone English question that fully captures references like "
        "'that committee', 'the previous article', etc. Return ONLY the rewritten question text. No explanations."
    )
    history_text = memory.to_text() or "(no history)"
    prompt = f"""System: {sys_rules}

[Recent conversation]
{history_text}

[Current question]
{question}

[Rewritten standalone question]
"""
    resp = client.models.generate_content(model=model, contents=prompt)
    text = getattr(resp, "text", "").strip()
    return text or question


# ----------------------------
# RAG prompt & formatting
# ----------------------------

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


def _clean_title(s: str) -> str:
    # remove trailing footnote digits/spaces (e.g., "Compensation4" -> "Compensation")
    return re.sub(r'\s*\d+\s*$', '', (s or '').strip())


def format_sources(docs):
    lines = []
    for d in docs:
        m = d.metadata or {}
        sec_letter = (m.get("section") or "").strip()
        sec_title  = (m.get("section_title") or "").strip()
        art_no     = (m.get("article_number") or "").strip()
        art_title  = _clean_title(m.get("article_title") or "")

        parts = []
        if sec_letter and sec_title:
            parts.append(f"Section {sec_letter} — {sec_title}")
        elif sec_title:
            parts.append(f"Section — {sec_title}")
        elif sec_letter:
            parts.append(f"Section {sec_letter}")

        if art_no and art_title:
            parts.append(f"Article {art_no} — {art_title}")
        elif art_title:
            parts.append(f"Article — {art_title}")
        elif art_no:
            parts.append(f"Article {art_no}")

        if not parts and m.get("type"):
            parts.append(f"type={m['type']}")

        lines.append(" • " + " | ".join(parts))
    return "\n".join(lines)

def format_sources_basic(docs):
    """Fallback: print file name + page (1-based) from base retriever docs."""
    lines, seen = [], set()
    for d in docs:
        m = d.metadata or {}
        src = m.get("source") or m.get("file_path") or m.get("path")
        pg  = m.get("page")
        if not src:
            continue
        name = Path(src).name
        line = f" • {name} p.{pg+1}" if isinstance(pg, int) else f" • {name}"
        if line not in seen:
            lines.append(line)
            seen.add(line)
    return "\n".join(lines)

def print_debug(retriever, docs):
    dbg = retriever.get_last_debug()
    print("\n=== Metadata Filter Debug ===\n")
    print(json.dumps(dbg, ensure_ascii=False, indent=2))

    print("\n=== Matched Documents (raw metadata) ===\n")
    for i, d in enumerate(docs):
        m = d.metadata or {}
        print(
            f"[{i}]",
            f"type={m.get('type')}",
            f"section={m.get('section')}",
            f"section_title={m.get('section_title')}",
            f"article_number={m.get('article_number')}",
            f"article_title={m.get('article_title')}",
            sep=" | "
        )


def answer_question(
    retriever,
    client,
    question: str,
    *,
    retrieval_query: str = None,
    model: str = DEFAULT_MODEL,
    show_debug: bool = False,
    faiss_index=None,                   # <--- חדש
) -> str:

    rq = retrieval_query or question


    docs = retriever.get_relevant_documents(rq)
    context = "\n\n---\n\n".join(d.page_content.strip() for d in docs)
    prompt = build_prompt(context, question)
    resp = client.models.generate_content(model=model, contents=prompt)
    answer = getattr(resp, "text", str(resp)).strip()

    print("\n=== Answer ===\n")
    print(answer)


    src_text = (format_sources(docs) or "").strip()

    if (not src_text) and faiss_index is not None:
        base_ret = faiss_index.as_retriever(search_kwargs={"k": 5})
        inv = getattr(base_ret, "invoke", None)
        raw_docs = inv(rq) if callable(inv) else base_ret.get_relevant_documents(rq)
        src_text = format_sources_basic(raw_docs).strip()

    print("\n=== Sources ===\n")
    print(src_text or " • (no sources)")

    if show_debug:
        print_debug(retriever, docs)

    return answer


# ----------------------------
# CLI / minimal REPL
# ----------------------------

def main():
    load_env()
    faiss_index = load_faiss_index(INDEX_DIR)

    parser = argparse.ArgumentParser(description="RAG CLI (Self-Query + MMR + Compression) with minimal conversation memory")
    parser.add_argument("question", nargs="*", help="If provided, runs one-shot. Otherwise starts REPL.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="LLM model name")
    parser.add_argument("--debug-meta", action="store_true", help="Print metadata filtering debug info")
    args = parser.parse_args()

    retriever = make_combined_retriever(faiss_index, llm_model=args.model)
    client = genai.Client()
    memory = ChatMemory(window_size=6)

    # One-shot
    question = " ".join(args.question).strip()
    if question:
        rq = rewrite_question_standalone(client, question, memory, model=args.model)
        _ = answer_question(
            retriever, client, question,
            retrieval_query=rq, model=args.model,
            show_debug=args.debug_meta,
            faiss_index=faiss_index,
        )
        return

    # Minimal REPL (no commands)
    print(f"RAG REPL — model: {args.model}")
    print("Type your question and press Enter. Type 'exit' or 'quit' to leave.\n")

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in {"exit", "quit", ":q"}:
            break

        try:
            memory.add_user(line)
            rq = rewrite_question_standalone(client, line, memory, model=args.model)
            answer_text = answer_question(
                retriever, client, line,
                retrieval_query=rq, model=args.model,
                show_debug=args.debug_meta,
                faiss_index=faiss_index,
            )
            memory.add_assistant(answer_text)
            print()
        except Exception as e:
            print(f"[error] {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
