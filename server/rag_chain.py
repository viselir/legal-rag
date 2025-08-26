# server/rag_chain.py
from typing import Dict, Any
try:
    from langchain_core.runnables import RunnableLambda
except Exception:
    RunnableLambda = None  # type: ignore

def _fake_rag(inputs: Dict[str, Any]) -> Dict[str, Any]:
    q = inputs.get("question", "")
    return {
        "answer": f"Echo: {q}\n\n(כאן תחזור תשובה אמיתית מה-RAG שלך)",
        "sources": ["international_agreements_uae_bit-eng.pdf p.20"]
    }

def get_chain():
    if RunnableLambda is None:
        class _Chain:
            def invoke(self, x):
                return _fake_rag(x)
        return _Chain()
    return RunnableLambda(_fake_rag)
