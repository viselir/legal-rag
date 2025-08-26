# config.py
from pathlib import Path
from functools import lru_cache
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from splitter import *

DEFAULT_MODEL = "gemini-2.5-flash"

ROOT = Path(__file__).resolve().parent
DOC_PATH = ROOT / "docs" / "international_agreements_uae_bit-eng.pdf"
INDEX_DIR = ROOT / "index" / "uae_bit_faiss"

@lru_cache(maxsize=1)
def load_pages():
    loader = PyPDFLoader(str(DOC_PATH))
    return loader.load()

def load_env():
    root = Path(__file__).resolve().parent
    load_dotenv(dotenv_path=root / ".env")


@lru_cache(maxsize=1)
def load_documents():
    pages = load_pages()
    return split_document(pages)