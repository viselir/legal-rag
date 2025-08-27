# main.py
from config import load_env, DEFAULT_MODEL
from chat_cli import repl

def main():
    import os;
    print(bool(os.environ.get("GOOGLE_API_KEY")))

# load_env()
    #raise SystemExit(repl(DEFAULT_MODEL))

if __name__ == "__main__":
    main()
