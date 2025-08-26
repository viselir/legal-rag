# retriever.py
import json
from typing import Dict, List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import Document
from langchain.retrievers.document_compressors import (
    LLMChainExtractor,
    EmbeddingsFilter,
    DocumentCompressorPipeline,
)
from embeddings import make_embeddings
from config import DEFAULT_MODEL


ALLOWED_META = {"type", "section_title", "article_title"}


def _safe_json_extract(text: str) -> Dict:
    """Parse strictly JSON from the LLM response (fenced or plain)."""
    text = text.strip()
    # Try to extract JSON from fenced code blocks if present
    if "```" in text:
        parts = text.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("{") and p.endswith("}"):
                try:
                    return json.loads(p)
                except json.JSONDecodeError:
                    pass
    # Plain JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _parse_query_with_llm(
    llm: ChatGoogleGenerativeAI, question: str
) -> Tuple[str, Dict[str, str], Optional[int]]:
    """
    Ask the LLM to extract:
      - query: rewritten/cleaned semantic query string (optional)
      - filters: {type?, section_title?, article_title?} (exact matches only)
      - k: optional integer override for top-k
    Return (query, filters, k_override)
    """
    sys_prompt = (
        "You are a query parser for a legal RAG system. "
        "Given a user question, output STRICT JSON with keys: "
        "`query` (string), `filters` (object with optional keys: type, section_title, article_title), "
        "and optional `k` (integer). "
        "Filters MUST be exact-match strings; omit keys you are not confident about. "
        "Return JSON ONLY, no prose."
    )
    user_msg = f"Question: {question}"
    resp = llm.invoke([("system", sys_prompt), ("human", user_msg)])
    raw = resp.content if hasattr(resp, "content") else str(resp)
    data = _safe_json_extract(raw)

    q = (data.get("query") or question).strip()
    filters = data.get("filters") or {}
    filters = {k: str(v).strip() for k, v in filters.items() if k in ALLOWED_META and str(v).strip()}

    k_override = data.get("k")
    try:
        k_override = int(k_override) if k_override is not None else None
    except (TypeError, ValueError):
        k_override = None

    return q, filters, k_override


def _faiss_supports_filter() -> bool:
    # FAISS in LangChain often supports equality-based filter dict; we’ll try and fall back if needed.
    return True


def _post_filter_by_metadata(docs: List[Document], filters: Dict[str, str]) -> List[Document]:
    if not filters:
        return docs
    out: List[Document] = []
    for d in docs:
        m = d.metadata or {}
        ok = all(str(m.get(k, "")).strip() == v for k, v in filters.items())
        if ok:
            out.append(d)
    return out


def _make_llm_extractor(llm_model: Optional[str] = None) -> LLMChainExtractor:
    llm = ChatGoogleGenerativeAI(model=llm_model or DEFAULT_MODEL, temperature=0)
    return LLMChainExtractor.from_llm(llm)


def _make_embeddings_filter(similarity_threshold: float = 0.3) -> EmbeddingsFilter:
    emb = make_embeddings()
    return EmbeddingsFilter(embeddings=emb, similarity_threshold=similarity_threshold)


class CombinedRetriever:
    """
    Self-Query (LLM-parsed filters) + MMR on FAISS + Compression pipeline.
    """

    def __init__(
        self,
        vs: FAISS,
        llm_model: Optional[str] = None,
        *,
        k: int = 8,
        fetch_k: int = 25,
        lambda_mult: float = 0.5,
        use_embeddings_filter: bool = True,
    ):
        self.last_debug: Dict[str, object] = {}
        self.vs = vs
        self.k = k
        self.fetch_k = fetch_k
        self.lambda_mult = lambda_mult
        self.use_embeddings_filter = use_embeddings_filter
        self.llm_model = llm_model or DEFAULT_MODEL
        self.llm = ChatGoogleGenerativeAI(model=self.llm_model, temperature=0)

        stages = []
        if self.use_embeddings_filter:
            stages.append(_make_embeddings_filter(0.3))
        stages.append(_make_llm_extractor(self.llm_model))
        self.pipeline = DocumentCompressorPipeline(transformers=stages)

    def get_relevant_documents(self, question: str) -> List[Document]:
        """
        Self-query via LLM -> build metadata filters & k -> MMR search on FAISS
        -> optional embeddings pre-filter -> LLM extractive compression.
        Also records a debug snapshot in self.last_debug for --debug-meta.
        """
        # 1) Parse user query to (semantic_query, filters, k_override)
        query_text, filters, k_override = _parse_query_with_llm(self.llm, question)
        k = k_override or self.k

        # Debug snapshot
        self.last_debug = {
            "parsed_query": query_text,
            "filters": filters,  # e.g., {"type": "article", "section_title": "..."}
            "k_final": k,
            "mmr": {"fetch_k": self.fetch_k, "lambda_mult": self.lambda_mult},
            "filtering": "none",
        }

        # 2) MMR search on FAISS (try metadata filter; else post-filter)
        try:
            if _faiss_supports_filter() and filters:
                retrieved_docs = self.vs.max_marginal_relevance_search(
                    query_text,
                    k=k,
                    fetch_k=self.fetch_k,
                    lambda_mult=self.lambda_mult,
                    filter=filters,  # equality-based metadata filter
                )
                self.last_debug["filtering"] = "vectorstore"
            else:
                retrieved_docs = self.vs.max_marginal_relevance_search(
                    query_text, k=k, fetch_k=self.fetch_k, lambda_mult=self.lambda_mult
                )
                if filters:
                    retrieved_docs = _post_filter_by_metadata(retrieved_docs, filters)
                    self.last_debug["filtering"] = "post"
        except TypeError:
            # Fallback if this FAISS version lacks the `filter=` kwarg
            retrieved_docs = self.vs.max_marginal_relevance_search(
                query_text, k=k, fetch_k=self.fetch_k, lambda_mult=self.lambda_mult
            )
            if filters:
                retrieved_docs = _post_filter_by_metadata(retrieved_docs, filters)
                self.last_debug["filtering"] = "post"

        self.last_debug["retrieved_before_compression"] = len(retrieved_docs)

        # 3) Compression pipeline: (EmbeddingsFilter?) -> LLMChainExtractor
        compressed_seq = self.pipeline.compress_documents(retrieved_docs, query=query_text)
        compressed_docs = list(compressed_seq)  # ensure List[Document] for typing/linting
        self.last_debug["returned_after_compression"] = len(compressed_docs)

        return compressed_docs

    def get_last_debug(self) -> Dict[str, object]:
         return self.last_debug

def make_combined_retriever(
    vs: FAISS,
    llm_model: Optional[str] = None,
    *,
    k: int = 8,
    fetch_k: int = 25,
    lambda_mult: float = 0.5,
    use_embeddings_filter: bool = True,
) -> CombinedRetriever:
    return CombinedRetriever(
        vs,
        llm_model=llm_model,
        k=k,
        fetch_k=fetch_k,
        lambda_mult=lambda_mult,
        use_embeddings_filter=use_embeddings_filter,
    )


if __name__ == "__main__":
    from config import load_env, INDEX_DIR
    from vectorstore import load_faiss_index

    load_env()
    faiss_index = load_faiss_index(INDEX_DIR)

    retr = make_combined_retriever(
        faiss_index,
        k=8,
        fetch_k=25,
        lambda_mult=0.5,
        use_embeddings_filter=True,
    )

    q = "In which Article is the investor–state dispute settlement mechanism described? Use section/article titles if helpful."
    docs = retr.get_relevant_documents(q)
    print(f"Returned {len(docs)} compressed chunks:\n")
    for i, d in enumerate(docs):
        m = d.metadata
        print(f"[{i}] type={m.get('type')} | section_title={m.get('section_title')} | article_title={m.get('article_title')}")
        print(d.page_content[:400].strip(), "...\n")
