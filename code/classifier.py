# code/classifier.py
"""
CLASSIFIER — Understands the ticket BEFORE searching for docs.

Why this matters:
  Without classification, the retriever searches blindly.
  With classification, we know exactly what category and urgency
  to look for, making retrieval and AI response much more accurate.

What it produces:
  - category: what type of problem is this?
  - urgency: how critical is it?
  - intent: what does the user actually want?
  - is_out_of_scope: is this even a valid support ticket?
"""

import re


# ─────────────────────────────────────────────────────────────
# CATEGORY DEFINITIONS
# Each category has keywords that identify it
# ─────────────────────────────────────────────────────────────

CATEGORIES = {
    # HackerRank categories
    "assessment": [
        "assessment", "test", "coding test", "score", "result",
        "submit", "submission", "proctoring", "webcam", "timer",
        "time limit", "extra time", "accommodation", "reinvite",
        "candidate", "zoom", "compatible", "plagiarism",
    ],
    "interview": [
        "interview", "mock interview", "live interview", "interviewer",
        "inactivity", "lobby", "screen share", "video",
    ],
    "account_access": [
        "login", "sign in", "password", "access", "locked out",
        "account", "workspace", "seat", "admin", "owner",
        "restore access", "remove user", "delete account", "google login",
    ],
    "billing_subscription": [
        "billing", "payment", "invoice", "subscription", "refund",
        "charge", "plan", "pricing", "cancel", "pause", "order",
        "money", "cost", "fee",
    ],
    "certificate": [
        "certificate", "certification", "name on certificate",
        "badge", "credential",
    ],
    "hiring_platform": [
        "hiring", "recruiter", "candidate", "invite", "job",
        "resume", "resume builder", "infosec", "security form",
    ],
    "technical_bug": [
        "not working", "broken", "error", "bug", "crash",
        "down", "failing", "issue", "problem", "glitch",
        "cannot", "can't", "unable", "doesn't work",
    ],
    "feature_request": [
        "would like", "can you add", "feature", "suggestion",
        "wish", "request", "could you", "please add", "improve",
    ],

    # Claude categories
    "claude_account": [
        "claude account", "claude workspace", "team", "claude access",
        "claude login", "claude subscription",
    ],
    "claude_privacy": [
        "private", "privacy", "delete conversation", "data",
        "training data", "crawl", "personal data", "gdpr",
    ],
    "claude_technical": [
        "claude api", "bedrock", "aws", "api key", "rate limit",
        "claude not working", "requests failing", "lti",
    ],
    "claude_education": [
        "professor", "student", "university", "college", "lti",
        "classroom", "education", "school",
    ],

    # Visa categories
    "card_lost_stolen": [
        "lost card", "stolen card", "card stolen", "card lost",
        "missing card", "report card",
    ],
    "fraud_dispute": [
        "fraud", "unauthorized", "dispute", "chargeback",
        "wrong product", "scam", "not authorized", "identity",
    ],
    "visa_travel": [
        "travel", "foreign", "abroad", "international",
        "traveller cheque", "exchange rate", "blocked card",
        "overseas",
    ],
    "visa_general": [
        "visa card", "visa rules", "minimum spend", "contactless",
        "merchant", "visa support", "visa help",
    ],

    # Cross-domain
    "out_of_scope": [
        "iron man", "actor", "movie", "weather", "recipe",
        "sports", "game", "music", "celebrity",
    ],
}


# ─────────────────────────────────────────────────────────────
# URGENCY LEVELS
# ─────────────────────────────────────────────────────────────

URGENCY_SIGNALS = {
    "critical": [
        "stolen", "fraud", "identity theft", "unauthorized",
        "emergency", "immediately", "urgent", "asap", "right now",
        "today", "compromised", "hacked",
    ],
    "high": [
        "cannot access", "locked out", "not working", "down",
        "failing", "blocker", "blocked", "refund", "payment failed",
        "assessment", "test", "scheduled",
    ],
    "medium": [
        "issue", "problem", "help", "question", "how to",
        "please", "need", "want",
    ],
    "low": [
        "feature", "suggestion", "curious", "wondering",
        "would like", "when", "what is",
    ],
}


def classify(issue: str, subject: str, company: str) -> dict:
    """
    Classify a support ticket before retrieval and AI processing.
    
    Returns:
    {
        "category": "assessment",           ← what type of problem
        "urgency": "high",                  ← how critical
        "intent": "fix_issue",              ← what user wants
        "is_out_of_scope": False,           ← irrelevant ticket?
        "search_terms": ["assessment", ...]  ← extra terms for retrieval
    }
    """
    text = (issue + " " + subject + " " + company).lower()
    
    # ── Detect category ───────────────────────────────────────
    category_scores = {}
    for category, keywords in CATEGORIES.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            category_scores[category] = score
    
    if category_scores:
        # Pick category with highest keyword match count
        best_category = max(category_scores, key=category_scores.get)
    else:
        best_category = "general"
    
    # ── Detect urgency ────────────────────────────────────────
    urgency = "medium"  # default
    for level in ["critical", "high", "medium", "low"]:
        signals = URGENCY_SIGNALS[level]
        if any(signal in text for signal in signals):
            urgency = level
            break
    
    # ── Detect intent ─────────────────────────────────────────
    intent = _detect_intent(text)
    
    # ── Check if out of scope ─────────────────────────────────
    is_out_of_scope = _is_out_of_scope(text, company)
    
    # ── Build extra search terms ──────────────────────────────
    # These help the retriever find better articles
    search_terms = _get_search_terms(best_category, text)
    
    return {
        "category": best_category,
        "urgency": urgency,
        "intent": intent,
        "is_out_of_scope": is_out_of_scope,
        "search_terms": search_terms,
    }


def _detect_intent(text: str) -> str:
    """What does the user actually want to happen?"""
    
    if any(w in text for w in ["delete", "remove", "cancel", "close account"]):
        return "delete_or_remove"
    
    if any(w in text for w in ["refund", "money back", "reimburs"]):
        return "get_refund"
    
    if any(w in text for w in ["how to", "how do i", "steps", "guide", "help me"]):
        return "get_instructions"
    
    if any(w in text for w in ["not working", "broken", "error", "failing", "down"]):
        return "fix_issue"
    
    if any(w in text for w in ["reschedule", "postpone", "change date"]):
        return "reschedule"
    
    if any(w in text for w in ["feature", "add", "suggestion", "would like"]):
        return "feature_request"
    
    if any(w in text for w in ["report", "stolen", "fraud", "unauthorized"]):
        return "report_problem"
    
    if any(w in text for w in ["update", "change", "modify", "edit"]):
        return "update_info"
    
    return "general_inquiry"


def _is_out_of_scope(text: str, company: str) -> bool:
    """
    Is this ticket completely irrelevant to the support domain?
    
    Examples of out-of-scope:
    - "Who is the actor in Iron Man?"
    - "What's the weather today?"
    - "Give me a recipe for pasta"
    - "Thank you, goodbye"
    """
    # Very short texts are often greetings or noise
    if len(text.strip()) < 10:
        return True
    
    # Thank you / goodbye messages
    if re.search(r"^(thank|thanks|bye|goodbye|ok|okay|great|awesome)\s*[.!]?$", 
                 text.strip()):
        return True
    
    # Out of scope keywords
    out_of_scope_kw = [
        "iron man", "movie", "actor", "actress", "weather",
        "recipe", "cook", "sports score", "celebrity", "song",
        "delete all files", "system files",
    ]
    if any(kw in text for kw in out_of_scope_kw):
        return True
    
    # If company is None/unknown AND no company keywords found
    if company.lower() in ["none", "unknown", ""] :
        company_signals = [
            "hackerrank", "assessment", "claude", "anthropic",
            "visa", "card", "payment", "test", "hiring",
        ]
        if not any(sig in text for sig in company_signals):
            return True
    
    return False


def _get_search_terms(category: str, text: str) -> list[str]:
    """
    Generate extra search terms based on category.
    These are added to the retrieval query for better results.
    """
    base_terms = {
        "assessment": ["test settings", "candidate access", "time limit"],
        "account_access": ["login", "password reset", "account settings"],
        "billing_subscription": ["subscription", "payment", "plan"],
        "card_lost_stolen": ["lost card", "stolen card", "report", "block"],
        "fraud_dispute": ["dispute", "unauthorized", "chargeback"],
        "technical_bug": ["troubleshoot", "fix", "workaround"],
        "interview": ["interview settings", "inactivity timeout"],
        "claude_privacy": ["delete conversation", "data retention"],
        "claude_technical": ["api", "integration", "error"],
    }
    
    return base_terms.get(category, [])