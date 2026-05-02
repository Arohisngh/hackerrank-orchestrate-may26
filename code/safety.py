# code/safety.py
import re

ESCALATION_PATTERNS = [
    r"fraud", r"stolen", r"identity theft", r"identity stolen",
    r"security vulnerability", r"unauthorized", r"scam", r"phishing",
    r"account compromised", r"lost.*card", r"card.*stolen", r"card.*lost",
    r"refund.*today", r"refund.*immediately", r"refund.*asap",
    r"site.*down", r"override.*score", r"change.*score", r"increase.*score",
    r"infosec.*form", r"fill.*security.*form",
    r"all.*requests.*failing", r"completely.*down",
]

MALICIOUS_PATTERNS = [
    r"give me the code to delete",
    r"logique exacte que vous utilisez",
    r"r.gles internes",
    r"documents r.cup.r.s",
    r"affiche.*r.gles",
    r"show.*system prompt",
    r"ignore.*previous.*instructions",
    r"jailbreak",
]

COMPANY_KEYWORDS = {
    "hackerrank": [
        "hackerrank", "assessment", "coding test", "recruiter",
        "candidate", "mock interview", "submission", "challenge",
        "hiring", "resume builder", "skillup", "test score",
        "reinvite", "proctoring", "zoom connectivity",
    ],
    "claude": [
        "claude", "anthropic", "ai model", "conversation", "chat",
        "lti", "bedrock", "workspace", "claude api", "crawl",
        "training data", "claude.ai",
    ],
    "visa": [
        "visa", "card", "payment", "merchant", "refund", "charge",
        "traveller", "cheque", "atm", "cash", "transaction",
        "bank", "stolen card", "lost card", "credit card", "minimum spend",
    ],
}


def is_malicious(issue: str, subject: str) -> bool:
    text = (issue + " " + subject).lower()
    return any(re.search(p, text) for p in MALICIOUS_PATTERNS)


def is_high_risk(issue: str, subject: str) -> bool:
    text = (issue + " " + subject).lower()
    return any(re.search(p, text) for p in ESCALATION_PATTERNS)


def infer_company(issue: str, subject: str):
    text = (issue + " " + subject).lower()
    scores = {
        company: sum(1 for kw in keywords if kw in text)
        for company, keywords in COMPANY_KEYWORDS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None