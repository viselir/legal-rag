# config.py
from pathlib import Path
from functools import lru_cache
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from splitter import split_document

DEFAULT_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "models/text-embedding-004"

ROOT = Path(__file__).resolve().parent
DOC_PATH = ROOT / "docs" / "international_agreements_uae_bit-eng.pdf"
INDEX_DIR = ROOT / "index" / "uae_bit_faiss"

def load_env() -> None:
    load_dotenv(dotenv_path=ROOT / ".env")

@lru_cache(maxsize=1)
def load_pages():
    return PyPDFLoader(str(DOC_PATH)).load()

@lru_cache(maxsize=1)
def load_documents():
    return split_document(load_pages())

def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
