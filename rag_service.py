# legal-rag/rag_service.py
from __future__ import annotations
import os
import sys
import shlex
import subprocess
import threading
from pathlib import Path
from typing import List, Dict, Tuple

HERE = Path(__file__).resolve().parent
LEGAL_RAG_DIR = Path(os.getenv("LEGAL_RAG_DIR") or HERE)

def _guess_python() -> Path:

    env_py = os.getenv("LEGAL_RAG_PYTHON")
    if env_py:
        p = Path(env_py)
        if p.exists():
            return p

    if os.name == "nt":
        cand = LEGAL_RAG_DIR / ".venv" / "Scripts" / "python.exe"
    else:
        cand = LEGAL_RAG_DIR / ".venv" / "bin" / "python"
    if cand.exists():
        return cand

    return Path(sys.executable)

PY_EXE: Path = _guess_python()
INDEX_SCRIPT = LEGAL_RAG_DIR / "index_cli.py"
ASK_SCRIPT   = LEGAL_RAG_DIR / "rag_cli.py"
SENTINEL     = LEGAL_RAG_DIR / ".rag_index_done"

_index_lock = threading.Lock()


def _utf8_env() -> dict:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    return env


def ensure_index_built(force: bool = False) -> None:

    force = force or os.getenv("RAG_FORCE_REINDEX", "0") in ("1", "true", "True", "yes")

    if not force and SENTINEL.exists():
        return

    with _index_lock:
        if not force and SENTINEL.exists():
            return
        if not INDEX_SCRIPT.exists():
            raise FileNotFoundError(f"index_cli.py not found at: {INDEX_SCRIPT}")

        cmd: list[str] = [str(PY_EXE), str(INDEX_SCRIPT)]
        extra = os.getenv("LEGAL_RAG_INDEX_ARGS")
        if extra:
            cmd += shlex.split(extra)

        proc = subprocess.run(
            cmd,
            cwd=str(LEGAL_RAG_DIR),
            capture_output=True,
            text=True,
            env=_utf8_env(),
        )

        if proc.returncode != 0:
            raise RuntimeError(
                "index_cli.py failed (rc={rc})\nSTDOUT:\n{out}\n\nSTDERR:\n{err}".format(
                    rc=proc.returncode, out=proc.stdout, err=proc.stderr
                )
            )

        try:
            SENTINEL.write_text("ok", encoding="utf-8")
        except Exception:
            pass


def _run_rag_cli(prompt: str) -> str:

    if not ASK_SCRIPT.exists():
        raise FileNotFoundError(f"rag_cli.py not found at: {ASK_SCRIPT}")

    flags = os.getenv("LEGAL_RAG_ASK_FLAG_SEQUENCE", "--prompt,--question,-q").split(",")
    last_err = None

    for raw_flag in flags:
        flag = raw_flag.strip()
        if not flag:
            continue

        cmd: list[str] = [str(PY_EXE), str(ASK_SCRIPT), flag, prompt]
        proc = subprocess.run(
            cmd,
            cwd=str(LEGAL_RAG_DIR),
            capture_output=True,
            text=True,
            env=_utf8_env(),
        )

        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()

        if proc.returncode == 0 and out:
            return out

        last_err = f"cmd={' '.join(cmd)}\nrc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"

    raise RuntimeError(f"rag_cli.py failed. Tried flags {flags}. Last attempt:\n{last_err}")


def _extract_sources_from_answer(answer: str) -> List[Dict]:
    sources: List[Dict] = []
    marker = "=== Sources ==="
    if marker not in answer:
        return sources

    lines = answer.split(marker, 1)[1].splitlines()
    for line in lines:
        clean = line.strip(" \t•-*")
        if clean:
            sources.append({"title": clean})
    return sources


def answer_question(prompt: str, history: List[Dict] | None = None, top_k: int = 4) -> Tuple[str, List[Dict]]:

    ensure_index_built(force=False)
    text = _run_rag_cli(prompt)
    sources = _extract_sources_from_answer(text)
    return text, sources
