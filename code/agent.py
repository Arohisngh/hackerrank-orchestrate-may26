# code/agent.py

import csv
import time
import pathlib

from retriever import load_corpus, retrieve_scored
from reranker import rerank, format_docs_for_context
from classifier import classify
from safety import is_malicious, is_high_risk, infer_company
from llm import call_llm


# 📁 Paths
REPO_ROOT = pathlib.Path(__file__).parent.parent
TICKETS_PATH = REPO_ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_PATH = REPO_ROOT / "support_tickets" / "output.csv"


# 🔧 Constants
COMPANY_MAP = {
    "hackerrank": "hackerrank",
    "claude": "claude",
    "visa": "visa"
}

VALID_STATUSES = {"replied", "escalated"}
VALID_REQUEST_TYPES = {"product_issue", "feature_request", "bug", "invalid"}

OUTPUT_COLUMNS = [
    "Issue", "Subject", "Company",
    "status", "product_area", "response", "justification", "request_type"
]


# 🔥 Fallback (safe)
def fallback(reason="error"):
    return {
        "status": "escalated",
        "product_area": "general_support",
        "response": "This issue requires human support.",
        "justification": f"Fallback: {reason}",
        "request_type": "product_issue"
    }


# 🧠 Core pipeline
def process_ticket(row, corpus, idf_cache):

    issue = (row.get("Issue") or "").strip()
    subject = (row.get("Subject") or "").strip()
    company_raw = (row.get("Company") or "").strip()

    # 🟢 Company resolve
    company_key = COMPANY_MAP.get(company_raw.lower())
    if not company_key:
        company_key = infer_company(issue, subject)

    company_display = (company_key or "Unknown").capitalize()

    # 🟢 Classification
    try:
        classification = classify(issue, subject, company_display)
    except Exception:
        classification = {}

    # 🟢 Malicious / invalid
    if is_malicious(issue, subject) or classification.get("is_out_of_scope"):
        return {
            "status": "replied",
            "product_area": "out_of_scope",
            "response": "This request cannot be handled by the system.",
            "justification": "Malicious or out-of-scope request.",
            "request_type": "invalid"
        }

    # 🟢 Risk detection
    high_risk = (
        is_high_risk(issue, subject)
        or classification.get("urgency") == "critical"
    )

    # 🟢 Retrieval
    search_query = f"{subject} {issue}"
    extra_terms = classification.get("search_terms", [])

    try:
        raw_docs = retrieve_scored(
            search_query,
            company_key,
            corpus,
            idf_cache,
            extra_terms=extra_terms,
            top_k=10
        )
    except Exception as e:
        return fallback(f"retrieval error: {e}")

    # 🟢 Rerank
    try:
        best_docs = rerank(search_query, raw_docs, classification, top_k=4)
        context = format_docs_for_context(best_docs)
    except Exception:
        context = ""

    # 🟢 LLM call (retry)
    result = None

    for attempt in range(3):
        try:
            result = call_llm(
                issue=issue,
                subject=subject,
                company=company_display,
                corpus_context=context,
                high_risk=high_risk,
                classification=classification
            )
            break
        except Exception as e:
            if attempt == 2:
                return fallback(f"LLM error: {e}")
            time.sleep(1)

    # 🟢 Validate response
    if not isinstance(result, dict):
        return fallback("invalid LLM response")

    if result.get("status") not in VALID_STATUSES:
        result["status"] = "escalated"

    if result.get("request_type") not in VALID_REQUEST_TYPES:
        result["request_type"] = "product_issue"

    return result


# 🚀 Main runner
def run():

    print("Support Triage Agent Running...\n")

    print("Loading corpus...")
    corpus = load_corpus()
    idf_cache = {}

    with open(TICKETS_PATH, encoding="utf-8") as f:
        tickets = list(csv.DictReader(f))

    results = []

    for i, row in enumerate(tickets, 1):
        print(f"[{i}/{len(tickets)}] Processing ticket...")

        output = process_ticket(row, corpus, idf_cache)

        print(f"-> {output['status']} | {output['request_type']}")

        results.append({**row, **output})

    # 💾 Save output
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_COLUMNS,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nDone. Output saved at:")
    print(OUTPUT_PATH)


# 🔑 Entry point
if __name__ == "__main__":
    run()