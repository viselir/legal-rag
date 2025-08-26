# main.py
from server.config import load_env, DEFAULT_MODEL
from server.chat_cli import repl

def main():
    load_env()
    raise SystemExit(repl(DEFAULT_MODEL))

if __name__ == "__main__":
    main()
