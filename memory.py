# memory.py
from dataclasses import dataclass, field
from typing import List
import json

@dataclass
class ChatTurn:
    role: str
    content: str

@dataclass
class ChatMemory:
    window_size: int = 6
    summary: str = ""
    turns: List[ChatTurn] = field(default_factory=list)

    def add_user(self, text: str) -> None:
        self.turns.append(ChatTurn("user", text)); self._trim()

    def add_assistant(self, text: str) -> None:
        self.turns.append(ChatTurn("assistant", text)); self._trim()

    def _trim(self) -> None:
        if len(self.turns) > self.window_size:
            self.turns = self.turns[-self.window_size:]

    def to_text(self) -> str:
        parts = []
        if self.summary.strip():
            parts.append(f"[Summary]\n{self.summary.strip()}\n")
        parts += [("User: " if t.role == "user" else "Assistant: ") + t.content.strip() for t in self.turns]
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
