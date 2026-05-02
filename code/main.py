# code/main.py
"""Entry point: load .env before any module that reads GOOGLE_API_KEY."""

from pathlib import Path

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_REPO_ROOT / ".env")
load_dotenv()

from agent import run  # noqa: E402

if __name__ == "__main__":
    run()
