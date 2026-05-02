# code/llm.py

import os
import pathlib
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=FutureWarning)
    import google.generativeai as genai
from dotenv import load_dotenv

from utils import extract_json as parse_response_json

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
load_dotenv(_REPO_ROOT / ".env")
load_dotenv()

MODEL_NAME = "gemini-1.5-flash"

_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not _api_key:
    raise ValueError(
        "Missing API key: set GOOGLE_API_KEY (or GEMINI_API_KEY) in the environment or .env file."
    )

genai.configure(api_key=_api_key)

_model = genai.GenerativeModel(
    MODEL_NAME,
    generation_config=genai.GenerationConfig(
        response_mime_type="application/json",
        temperature=0.2,
    ),
)


def extract_json(text: str) -> dict:
    """Parse model output as a JSON object (delegates to shared safe parser)."""
    if not text or not text.strip():
        raise ValueError("Empty model response")
    return parse_response_json(text)


SYSTEM_PROMPT = """You are a support triage agent for HackerRank, Claude (product), and Visa.

CRITICAL RULES:
1. ONLY use information from the CORPUS EXCERPTS provided.
2. If corpus lacks enough information → escalate.
3. Never invent details.
4. Sensitive issues → always escalate.

Return ONLY JSON:
{
  "status": "replied or escalated",
  "product_area": "account_access, billing, assessment, fraud, privacy, technical, general_support, security",
  "response": "user response",
  "justification": "reason",
  "request_type": "product_issue or feature_request or bug or invalid"
}
"""


def _response_text(response) -> str:
    """Get text from a GenerateContentResponse; handles blocks and partial responses."""
    if response is None:
        raise ValueError("No response object from API")
    try:
        t = getattr(response, "text", None)
        if t is not None:
            return t.strip()
    except ValueError:
        pass
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        raise ValueError("Model returned no candidates (content may be blocked or empty).")
    parts = getattr(candidates[0].content, "parts", None) or []
    chunks = []
    for p in parts:
        txt = getattr(p, "text", None)
        if txt:
            chunks.append(txt)
    out = "".join(chunks).strip()
    if not out:
        raise ValueError("Model response had no extractable text.")
    return out


def call_llm(
    issue: str,
    subject: str,
    company: str,
    corpus_context: str,
    high_risk: bool,
    classification: dict,
) -> dict:
    risk_note = ""
    if high_risk:
        risk_note = "WARNING: High risk ticket. Prefer escalation if unsure."

    classification_context = f"""
Category: {classification.get('category', 'unknown')}
Urgency: {classification.get('urgency', 'medium')}
Intent: {classification.get('intent', 'unknown')}
"""

    prompt = f"""
{SYSTEM_PROMPT}

SUPPORT TICKET:
Company: {company}
Subject: {subject}
Issue: {issue}

{classification_context}

CORPUS:
{corpus_context}

{risk_note}

Return ONLY JSON.
"""

    try:
        response = _model.generate_content(prompt)
    except Exception as e:
        raise RuntimeError(f"Gemini API request failed: {e}") from e

    text = _response_text(response)
    return extract_json(text)
