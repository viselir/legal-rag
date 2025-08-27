# chat_cli.py
import os
import sys
import argparse

# Load ..env from the project root explicitly (robust for PyCharm run configs)
from config import load_env, DEFAULT_MODEL
load_env()
from google import genai


def ask(prompt: str, model: str) -> int:

    try:
        if not os.getenv("GOOGLE_API_KEY"):
            print("Error: GOOGLE_API_KEY not set. Put it in ..env", file=sys.stderr)
            return 2

        client = genai.Client()
        resp = client.models.generate_content(model=model, contents=prompt)
        text = getattr(resp, "text", None)
        if not text:

            print(repr(resp))
        else:
            print(text)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def repl(model: str) -> int:

    try:
        if not os.getenv("GOOGLE_API_KEY"):
            print("Error: GOOGLE_API_KEY not set. Put it in ..env", file=sys.stderr)
            return 2

        client = genai.Client()
        print(f"Gemini CLI — model: {model}")
        print("Type your prompt and press Enter. Type 'exit' to quit.\n")

        while True:
            prompt = input("> ").strip()
            if not prompt:
                continue
            if prompt.lower() in {"exit", "quit", ":q"}:
                break

            try:
                resp = client.models.generate_content(model=model, contents=prompt)
                print(getattr(resp, "text", repr(resp)))
                print()
            except Exception as e:
                print(f"[error] {e}", file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        print()
        return 130


def main():
    parser = argparse.ArgumentParser(
        description="Simple Gemini CLI: send prompts and print responses."
    )
    parser.add_argument(
        "-p", "--prompt",
        help="Prompt to send. Use '-' to read from STDIN (e.g., pipe a file). "
             "If omitted, runs an interactive REPL."
    )
    parser.add_argument(
        "-m", "--model",
        default=DEFAULT_MODEL,
        help=f"Model name (default: {DEFAULT_MODEL})"
    )

    args = parser.parse_args()

    if args.prompt is None:
        # Interactive mode
        raise SystemExit(repl(args.model))
    else:
        # One-shot mode (supports piping: chat_cli.py -p - < file.txt)
        prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
        raise SystemExit(ask(prompt, args.model))


if __name__ == "__main__":
    main()
