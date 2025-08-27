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
from config import DEFAULT_MODEL

ALLOWED_META = {"type", "section_title", "article_title"}

def _safe_json_extract(text: str) -> Dict:
    # Extract JSON from fenced blocks if present; otherwise parse raw.
    text = text.strip()
    if "```" in text:
        for p in text.split("```"):
            p = p.strip()
            if p.startswith("{") and p.endswith("}"):
                try:
                    return json.loads(p)
                except json.JSONDecodeError:
                    pass
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}

def _parse_query_with_llm(llm: ChatGoogleGenerativeAI, question: str) -> Tuple[str, Dict[str, str], Optional[int]]:
    # Ask LLM to produce JSON: {"query": str, "filters": {...}, "k": int?}
    sys_prompt = (
        "You are a query parser for a legal RAG system. "
        "Given a user question, output STRICT JSON with keys: "
        "`query` (string), `filters` (object with optional keys: type, section_title, article_title), "
        "and optional `k` (integer). Filters MUST be exact strings. Return JSON ONLY."
    )
    resp = llm.invoke([("system", sys_prompt), ("human", f"Question: {question}")])
    raw = resp.content if hasattr(resp, "content") else str(resp)
    data = _safe_json_extract(raw)

    q = (data.get("query") or question).strip()
    filters = {
        k: str(v).strip()
        for k, v in (data.get("filters") or {}).items()
        if k in ALLOWED_META and str(v).strip()
    }
    try:
        k_override = int(data.get("k")) if data.get("k") is not None else None
    except (TypeError, ValueError):
        k_override = None
    return q, filters, k_override

def _post_filter_by_metadata(documents: List[Document], filters: Dict[str, str]) -> List[Document]:
    # Simple equality-based post filter when vectorstore filter is unavailable.
    if not filters:
        return documents
    out: List[Document] = []
    for d in documents:
        m = d.metadata or {}
        if all(str(m.get(k, "")).strip() == v for k, v in filters.items()):
            out.append(d)
    return out

def _make_llm_extractor(llm_model: Optional[str] = None) -> LLMChainExtractor:
    return LLMChainExtractor.from_llm(
        ChatGoogleGenerativeAI(model=llm_model or DEFAULT_MODEL, temperature=0)
    )

def _make_embeddings_filter(similarity_threshold: float) -> EmbeddingsFilter:
    # Local import prevents "unused import" when the filter is disabled.
    from embeddings import make_embeddings  # import inside function by design
    return EmbeddingsFilter(
        embeddings=make_embeddings(),
        similarity_threshold=similarity_threshold,
    )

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
        fetch_k: int = 40,
        lambda_mult: float = 0.6,
        similarity_threshold: float = 0.30,
        use_embeddings_filter: bool = True,
    ):
        # Config
        self.vs = vs
        self.k = k
        self.fetch_k = fetch_k
        self.lambda_mult = lambda_mult
        self.llm_model = llm_model or DEFAULT_MODEL
        self.llm = ChatGoogleGenerativeAI(model=self.llm_model, temperature=0)
        self.last_debug: Dict[str, object] = {}

        # Compression pipeline: (optional EmbeddingsFilter) -> LLMChainExtractor
        stages = []
        if use_embeddings_filter:
            stages.append(_make_embeddings_filter(similarity_threshold))
        stages.append(_make_llm_extractor(self.llm_model))
        self.pipeline = DocumentCompressorPipeline(transformers=stages)

    def get_relevant_documents(self, question: str) -> List[Document]:
        # 1) Self-query to get query text, filters and optional k override
        query_text, filters, k_override = _parse_query_with_llm(self.llm, question)
        k = k_override or self.k
        self.last_debug = {
            "parsed_query": query_text,
            "filters": filters,
            "k_final": k,
            "mmr": {"fetch_k": self.fetch_k, "lambda_mult": self.lambda_mult},
            "filtering": "none",
        }

        # 2) FAISS MMR search with optional metadata filter (fallback to post-filter)
        try:
            retrieved = self.vs.max_marginal_relevance_search(
                query_text,
                k=k,
                fetch_k=self.fetch_k,
                lambda_mult=self.lambda_mult,
                filter=filters if filters else None,
            )
            self.last_debug["filtering"] = "vectorstore" if filters else "none"
        except TypeError:
            retrieved = self.vs.max_marginal_relevance_search(
                query_text, k=k, fetch_k=self.fetch_k, lambda_mult=self.lambda_mult
            )
            if filters:
                retrieved = _post_filter_by_metadata(retrieved, filters)
                self.last_debug["filtering"] = "post"

        self.last_debug["retrieved_before_compression"] = len(retrieved)

        # 3) Compression
        compressed = list(self.pipeline.compress_documents(retrieved, query=query_text))
        self.last_debug["returned_after_compression"] = len(compressed)
        return compressed

    def get_last_debug(self) -> Dict[str, object]:
        return self.last_debug

def make_combined_retriever(
    vs: FAISS,
    llm_model: Optional[str] = None,
    *,
    k: int = 8,
    fetch_k: int = 40,
    lambda_mult: float = 0.6,
    similarity_threshold: float = 0.30,
    use_embeddings_filter: bool = True,
) -> CombinedRetriever:
    return CombinedRetriever(
        vs,
        llm_model=llm_model,
        k=k,
        fetch_k=fetch_k,
        lambda_mult=lambda_mult,
        similarity_threshold=similarity_threshold,
        use_embeddings_filter=use_embeddings_filter,
    )

if __name__ == "__main__":
    from config import load_env, INDEX_DIR
    from embeddings import make_embeddings
    from vectorstore import load_index as load_faiss_index

    load_env()
    emb = make_embeddings()
    faiss = load_faiss_index(INDEX_DIR, embeddings=emb)
    retriever = make_combined_retriever(faiss)
    matched = retriever.get_relevant_documents("Which Article defines investor–State dispute settlement?")
    print(len(matched))
