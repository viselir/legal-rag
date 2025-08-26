from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskIn(BaseModel):
    question: str

@app.post("/ask")
def ask(inp: AskIn):
    from server.rag_chain import get_chain
    chain = get_chain()
    out = chain.invoke({"question": inp.question})
    return out
