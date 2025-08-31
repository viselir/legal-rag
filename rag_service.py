# legal-rag/rag_service.py
from __future__ import annotations
import os, sys, shlex, subprocess, threading
from pathlib import Path
from typing import List, Dict, Tuple

# ---------- Paths & env ----------
HERE = Path(__file__).resolve().parent
LEGAL_RAG_DIR = Path(os.getenv("LEGAL_RAG_DIR") or HERE).resolve()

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
    return cand if cand.exists() else Path(sys.executable)

PY_EXE: Path = _guess_python()

DEFAULT_ASK = LEGAL_RAG_DIR / "chat_cli.py"  # נעדיף one-shot
ASK_SCRIPT = Path(os.getenv("LEGAL_RAG_ASK_SCRIPT", str(DEFAULT_ASK))).resolve()

INDEX_SCRIPT = LEGAL_RAG_DIR / "index_cli.py"
SENTINEL     = LEGAL_RAG_DIR / ".rag_index_done"

_index_lock = threading.Lock()

def _utf8_env() -> dict:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    return env

# ---------- Index ----------
def ensure_index_built(force: bool = False) -> None:
    force = force or os.getenv("RAG_FORCE_REINDEX", "0").lower() in ("1","true","yes")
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
            cmd, cwd=str(LEGAL_RAG_DIR),
            capture_output=True, env=_utf8_env()
        )
        if proc.returncode != 0:
            out = (proc.stdout or b"").decode("utf-8", "replace")
            err = (proc.stderr or b"").decode("utf-8", "replace")
            raise RuntimeError(f"index_cli.py failed (rc={proc.returncode})\nSTDOUT:\n{out}\n\nSTDERR:\n{err}")
        try:
            SENTINEL.write_text("ok", encoding="utf-8")
        except Exception:
            pass

# ---------- Ask ----------
def _detect_flag(script: Path) -> str | None:
    # נזהה דגל one-shot לפי ה-help
    try:
        proc = subprocess.run(
            [str(PY_EXE), str(script), "--help"],
            cwd=str(LEGAL_RAG_DIR),
            capture_output=True, env=_utf8_env(), timeout=20
        )
        help_out = ((proc.stdout or b"") + b"\n" + (proc.stderr or b"")).decode("utf-8", "ignore")
    except Exception:
        help_out = ""
    candidates = [f.strip() for f in os.getenv(
        "LEGAL_RAG_ASK_FLAG_SEQUENCE", "-q,--prompt,--question,--text,--ask"
    ).split(",") if f.strip()]
    for f in candidates:
        if f in help_out:
            return f
    return None

def _run_oneshot_cli(prompt: str) -> str:
    flag = _detect_flag(ASK_SCRIPT)
    if not flag:
        raise RuntimeError("no one-shot flag detected")
    cmd = [str(PY_EXE), str(ASK_SCRIPT), flag, prompt]
    proc = subprocess.run(
        cmd, cwd=str(LEGAL_RAG_DIR),
        capture_output=True, env=_utf8_env(), timeout=int(os.getenv("LEGAL_RAG_TIMEOUT","180"))
    )
    out = (proc.stdout or b"").decode("utf-8", "replace").strip()
    err = (proc.stderr or b"").decode("utf-8", "replace").strip()
    if proc.returncode == 0 and out:
        return out
    raise RuntimeError(f"{ASK_SCRIPT.name} failed (flag {flag}).\nrc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}")

def _run_repl_cli(prompt: str) -> str:
    # שולחים UTF-8 ב-bytes; הילד יפענח ב-UTF-8 (PYTHONUTF8=1)
    cmd = [str(PY_EXE), str(ASK_SCRIPT)]
    try:
        proc = subprocess.run(
            cmd, cwd=str(LEGAL_RAG_DIR),
            input=(prompt + "\nexit\n").encode("utf-8"),
            capture_output=True, env=_utf8_env(),
            timeout=int(os.getenv("LEGAL_RAG_TIMEOUT","180"))
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"{ASK_SCRIPT.name} (REPL) timed out after {e.timeout}s")
    out = (proc.stdout or b"").decode("utf-8", "replace").strip()
    err = (proc.stderr or b"").decode("utf-8", "replace").strip()
    if proc.returncode == 0 and out:
        return out
    raise RuntimeError(f"{ASK_SCRIPT.name} (REPL) failed.\nrc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}")

def _run_rag(prompt: str) -> str:
    name = ASK_SCRIPT.name.lower()
    if name == "rag_cli.py":
        return _run_repl_cli(prompt)
    try:
        return _run_oneshot_cli(prompt)
    except Exception:
        return _run_repl_cli(prompt)

# ---------- Sources parsing ----------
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

# ---------- Public API ----------
def answer_question(prompt: str, history: List[Dict] | None = None, top_k: int = 4) -> Tuple[str, List[Dict]]:
    ensure_index_built(force=False)
    text = _run_rag(prompt)
    sources = _extract_sources_from_answer(text)
    return text, sources
