# memory.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import json
from google import genai


@dataclass
class ChatTurn:
    role: str   # "user" | "assistant"
    content: str


@dataclass
class ChatMemory:
    window_size: int = 6
    summary: str = ""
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
        parts = []
        if self.summary.strip():
            parts.append(f"[Summary]\n{self.summary.strip()}\n")
        for t in self.turns:
            who = "User" if t.role == "user" else "Assistant"
            parts.append(f"{who}: {t.content.strip()}")
        return "\n".join(parts).strip()

    def save_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for t in self.turns:
                f.write(json.dumps({"role": t.role, "content": t.content}, ensure_ascii=False) + "\n")

    def load_jsonl(self, path: str) -> None:
        self.turns.clear()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                self.turns.append(ChatTurn(obj["role"], obj["content"]))
        self._trim()


def rewrite_question_standalone(
    client: genai.Client,
    user_question: str,
    memory: ChatMemory,
) -> str:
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
{user_question}

[Rewritten standalone question]
"""
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    text = getattr(resp, "text", "").strip()
    return text or user_question
