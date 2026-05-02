# code/reranker.py
"""
RERANKER — Picks the BEST articles from retrieval results.

Why this matters:
  retriever.py finds the top 10 articles by keyword overlap.
  But keyword overlap alone isn't perfect.
  
  Example problem:
    Ticket: "my visa card was stolen"
    retriever finds: [general visa page, card rules, travel page, 
                      fraud page, merchant page...]
    
    The fraud page is actually MOST relevant, but might not rank #1
    just by keyword count.
  
  Reranker does a SECOND PASS:
  - Checks how many KEY PHRASES match (not just single words)
  - Checks if the category matches the article topic
  - Checks if the article actually contains actionable steps
  - Promotes articles with specific information (phone numbers, steps)
  - Demotes generic/index articles

Final result: top 4 articles that are genuinely most useful.
"""

import re


def rerank(
    query: str,
    docs: list[dict],
    classification: dict,
    top_k: int = 4,
) -> list[dict]:
    """
    Rerank retrieved documents using multiple scoring signals.
    
    Args:
        query: original search query (ticket text)
        docs: list of dicts with 'path', 'text', 'score' from retriever
        classification: output from classifier.py
        top_k: how many docs to return after reranking
    
    Returns:
        Top k docs, reranked by combined score
    """
    if not docs:
        return []
    
    category = classification.get("category", "")
    intent = classification.get("intent", "")
    urgency = classification.get("urgency", "medium")
    search_terms = classification.get("search_terms", [])
    
    scored_docs = []
    
    for doc in docs:
        text = doc.get("text", "").lower()
        path = doc.get("path", "").lower()
        base_score = doc.get("score", 0.0)
        
        bonus = 0.0
        
        # ── Signal 1: Key phrase matching ─────────────────────
        # Multi-word phrases are much more specific than single words
        query_lower = query.lower()
        phrases = _extract_phrases(query_lower)
        for phrase in phrases:
            if phrase in text:
                bonus += 2.0   # Phrase match is worth 2x single word
        
        # ── Signal 2: Search term bonuses ─────────────────────
        # Extra terms from classifier that indicate relevance
        for term in search_terms:
            if term in text:
                bonus += 1.5
        
        # ── Signal 3: Category-path alignment ─────────────────
        # If the article's folder path matches the category, it's probably right
        category_path_map = {
            "assessment": ["screen", "assess", "candidate", "test"],
            "interview": ["engage", "interview"],
            "account_access": ["account", "login", "settings", "user"],
            "billing_subscription": ["billing", "payment", "subscription"],
            "card_lost_stolen": ["consumer", "support", "travel"],
            "fraud_dispute": ["fraud", "dispute", "consumer"],
            "visa_travel": ["travel", "consumer"],
            "claude_privacy": ["privacy", "support", "data"],
            "claude_technical": ["api", "console", "bedrock"],
            "claude_education": ["education", "lti"],
            "technical_bug": ["general", "troubleshoot", "help"],
        }
        path_keywords = category_path_map.get(category, [])
        for kw in path_keywords:
            if kw in path:
                bonus += 1.0
        
        # ── Signal 4: Actionable content bonus ────────────────
        # Articles with steps, numbers, or links are more useful
        if re.search(r"\d+\.", text):          # Numbered steps
            bonus += 0.5
        if re.search(r"https?://", text):      # URLs
            bonus += 0.3
        if re.search(r"\+?[\d\s\-]{7,}", text):  # Phone numbers
            bonus += 0.5
        if re.search(r"step \d|step-by-step", text):
            bonus += 0.5
        
        # ── Signal 5: Intent alignment ────────────────────────
        intent_signals = {
            "get_instructions": ["how to", "steps", "follow", "click", "go to"],
            "fix_issue": ["troubleshoot", "resolve", "fix", "workaround", "solution"],
            "get_refund": ["refund", "reimburs", "credit", "return"],
            "report_problem": ["report", "contact", "call", "notify"],
            "delete_or_remove": ["delete", "remove", "deactivate", "cancel"],
        }
        for signal in intent_signals.get(intent, []):
            if signal in text:
                bonus += 0.8
        
        # ── Signal 6: Penalize generic index/overview pages ───
        # Index files just list other articles — not directly useful
        if path.endswith("index.md") or "index" in path:
            bonus -= 1.5
        if text.startswith("# index") or "## root" in text[:200].lower():
            bonus -= 1.0
        
        # ── Signal 7: Urgency bonus ───────────────────────────
        # For critical tickets, prefer articles with emergency contacts
        if urgency == "critical":
            emergency_words = ["emergency", "immediately", "24/7", "hotline", "urgent"]
            for word in emergency_words:
                if word in text:
                    bonus += 1.0
        
        # Final score = base retrieval score + all bonuses
        final_score = base_score + bonus
        scored_docs.append((final_score, doc))
    
    # Sort by final score (highest first)
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # Return top k documents
    return [doc for _, doc in scored_docs[:top_k]]


def _extract_phrases(text: str) -> list[str]:
    """
    Extract 2-3 word phrases from text.
    These are more specific than single words for matching.
    
    Example: "stolen visa card" → ["stolen visa", "visa card", "stolen visa card"]
    """
    words = text.split()
    phrases = []
    
    # 2-word phrases
    for i in range(len(words) - 1):
        phrase = words[i] + " " + words[i + 1]
        if len(phrase) > 6:  # Skip very short phrases
            phrases.append(phrase)
    
    # 3-word phrases
    for i in range(len(words) - 2):
        phrase = words[i] + " " + words[i + 1] + " " + words[i + 2]
        if len(phrase) > 10:
            phrases.append(phrase)
    
    return phrases


def format_docs_for_context(docs: list[dict], max_chars_per_doc: int = 1800) -> str:
    """
    Format reranked docs into a clean context string for the AI.
    Each doc gets a header showing its source path.
    """
    if not docs:
        return "(No relevant documentation found)"
    
    chunks = []
    for doc in docs:
        path = doc.get("path", "unknown")
        text = doc.get("text", "")
        
        # Truncate if too long
        if len(text) > max_chars_per_doc:
            text = text[:max_chars_per_doc] + "\n[... truncated ...]"
        
        chunks.append(f"### SOURCE: [{path}]\n{text}")
    
    return "\n\n---\n\n".join(chunks)