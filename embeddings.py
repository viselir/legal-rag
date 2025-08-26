# embeddings.py
from langchain_google_genai import GoogleGenerativeAIEmbeddings

def make_embeddings():
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
