# code/retriever.py
"""
RETRIEVER — Loads all help articles and finds relevant ones.

Updated to:
- Return scored dicts (not just strings) so reranker can work
- Accept extra search terms from classifier
- Support returning top 10 (reranker then picks top 4)
"""

import re
import math
import pathlib
from collections import defaultdict
from utils import clean_text, truncate_to_token_limit

DATA_ROOT = pathlib.Path(__file__).parent.parent / "data"


def tokenize(text: str) -> set:
    """Split text into unique lowercase words."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def load_corpus() -> dict:
    """
    Load all markdown help articles from data/ folder.
    Returns: {"hackerrank": [...], "claude": [...], "visa": [...]}
    Each item: {"path": str, "text": str, "tokens": set}
    """
    corpus = {"hackerrank": [], "claude": [], "visa": []}

    for company in corpus:
        company_dir = DATA_ROOT / company
        if not company_dir.exists():
            continue

        for md_file in sorted(company_dir.rglob("*.md")):
            try:
                raw = md_file.read_text(encoding="utf-8", errors="ignore")

                # Strip YAML frontmatter
                if raw.startswith("---"):
                    parts = raw.split("---", 2)
                    if len(parts) >= 3:
                        raw = parts[2].strip()

                text = clean_text(raw)
                rel_path = str(md_file.relative_to(DATA_ROOT / company))

                corpus[company].append({
                    "path": rel_path,
                    "text": truncate_to_token_limit(text, max_tokens=3000),
                    "tokens": tokenize(text),
                })
            except Exception:
                pass

    return corpus


def build_idf(docs: list) -> dict:
    """
    Build IDF (Inverse Document Frequency) table.
    Common words get low scores. Rare words get high scores.
    """
    N = len(docs)
    df = defaultdict(int)
    for doc in docs:
        for token in doc["tokens"]:
            df[token] += 1

    return {
        token: math.log((N + 1) / (count + 1)) + 1
        for token, count in df.items()
    }


def retrieve_scored(
    query: str,
    company: str,
    corpus: dict,
    idf_cache: dict,
    extra_terms: list[str] = None,
    top_k: int = 10,
) -> list[dict]:
    """
    Find top_k most relevant docs and return them WITH their scores.
    Scores are needed by the reranker for its second-pass ranking.
    
    Args:
        query: search query (ticket text)
        company: which company's docs to search
        corpus: loaded corpus
        idf_cache: cached IDF tables
        extra_terms: additional search terms from classifier
        top_k: how many docs to retrieve (reranker picks best 4)
    
    Returns:
        List of dicts: {"path", "text", "tokens", "score"}
    """
    # Build full query including extra terms from classifier
    full_query = query
    if extra_terms:
        full_query += " " + " ".join(extra_terms)
    
    query_tokens = tokenize(full_query)
    docs = corpus.get(company, [])

    if not docs:
        return []

    # Build IDF once per company, cache it
    if company not in idf_cache:
        idf_cache[company] = build_idf(docs)
    idf = idf_cache[company]

    # Score each doc
    scored = []
    for doc in docs:
        score = sum(
            idf.get(token, 1.0)
            for token in query_tokens
            if token in doc["tokens"]
        )
        if score > 0:
            # Add score to doc dict for reranker
            scored_doc = {**doc, "score": score}
            scored.append((score, scored_doc))

    # Sort highest score first
    scored.sort(key=lambda x: x[0], reverse=True)

    return [doc for _, doc in scored[:top_k]]