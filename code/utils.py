# code/utils.py
"""
UTILITIES — Shared helper functions used across all files.

Contains:
- Text cleaning
- JSON extraction (handles messy AI output)
- Logging
- Token counting estimate
"""

import re
import json
import pathlib
import datetime

# Log file location (required by AGENTS.md)
LOG_DIR = pathlib.Path.home() / "hackerrank_orchestrate"
LOG_FILE = LOG_DIR / "log.txt"


def setup_log():
    """Create log directory and file if they don't exist."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_FILE.exists():
        LOG_FILE.write_text("# HackerRank Orchestrate Log\n\n", encoding="utf-8")


def write_log(title: str, user_prompt: str, agent_summary: str, actions: list[str]):
    """
    Append one entry to the log file.
    Format required by AGENTS.md section 5.2
    """
    setup_log()
    timestamp = datetime.datetime.now().isoformat()
    
    entry = f"""
## [{timestamp}] {title[:80]}

User Prompt (verbatim, secrets redacted):
{user_prompt}

Agent Response Summary:
{agent_summary}

Actions:
{"".join(f"* {a}" + chr(10) for a in actions)}
Context:
tool=google-gemini
branch=main
repo_root={pathlib.Path(__file__).parent.parent}
worktree=main
parent_agent=none
"""
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(entry)


def clean_text(text: str) -> str:
    """
    Clean text for processing:
    - Remove extra whitespace
    - Normalize newlines
    - Strip leading/trailing spaces
    """
    text = text.strip()
    text = re.sub(r"\r\n", "\n", text)       # Windows line endings
    text = re.sub(r"\n{3,}", "\n\n", text)   # Multiple blank lines → max 2
    text = re.sub(r" {2,}", " ", text)        # Multiple spaces → single space
    return text


def extract_json(raw_text: str) -> dict:
    """
    Extract JSON from AI response even if it has extra text around it.
    
    Handles these cases:
    - Clean JSON: {"status": "replied"}
    - Fenced JSON: ```json {"status": "replied"} ```
    - JSON with text before/after: "Here is my answer: {"status": "replied"}"
    """
    # Remove markdown code fences
    text = re.sub(r"^```json\s*", "", raw_text.strip())
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    
    decoder = json.JSONDecoder()

    # Try direct parse first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # First balanced `{ ... }` object (handles nested braces)
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Could not extract JSON object from: {raw_text[:200]!r}")


def estimate_tokens(text: str) -> int:
    """
    Rough estimate of token count.
    Rule of thumb: 1 token ≈ 4 characters in English.
    Used to avoid sending too much text to the API.
    """
    return len(text) // 4


def truncate_to_token_limit(text: str, max_tokens: int = 3000) -> str:
    """
    Truncate text to stay under a token limit.
    Cuts at a sentence boundary if possible.
    """
    max_chars = max_tokens * 4
    
    if len(text) <= max_chars:
        return text
    
    # Try to cut at sentence boundary
    truncated = text[:max_chars]
    last_period = truncated.rfind(".")
    if last_period > max_chars * 0.8:  # Only if period is near the end
        return truncated[:last_period + 1]
    
    return truncated


def format_ticket_preview(issue: str, max_len: int = 55) -> str:
    """Format a ticket for terminal display (single line, limited length)."""
    preview = issue.replace("\n", " ").strip()
    if len(preview) > max_len:
        preview = preview[:max_len] + "..."
    return preview