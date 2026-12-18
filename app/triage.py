"""Ticket triage with a prompt template. Real model if available, keyword stub otherwise."""
import json
import re

from app.llm import get_llm

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
KEYWORDS = {
    "delivery_delay": ["late", "delay", "waiting", "rider", "hour", "increasing", "reached"],
    "refund": ["refund", "money back", "reimburse"],
    "wrong_item": ["wrong", "missing", "different", "someone else"],
    "payment_failure": ["payment", "deducted", "charged", "debited", "declined"],
    "food_quality": ["cold", "stale", "bad", "hair", "soggy", "oily", "quality", "smelled"],
    "account": ["log in", "account", "otp", "phone number", "address"],
}


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _stub(text, prompt):
    """Keyword rules; the few-shot stub also falls back on the most similar worked example."""
    low = text.lower()
    hits = {label: sum(word in low for word in words) for label, words in KEYWORDS.items()}
    if max(hits.values()) > 0:
        return json.dumps({"category": max(LABELS, key=lambda label: hits[label])})
    examples = re.findall(r"Ticket: (.*)\nAnswer: \{\"category\": \"(\w+)\"\}", prompt)
    if examples:
        best = max(examples, key=lambda e: len(_tokens(e[0]) & _tokens(text)))
        return json.dumps({"category": best[1]})
    return "I am not sure."


def classify_ticket(text, prompt):
    """Return one of the six labels, or None when the output is unparsable or invalid."""
    filled = prompt.replace("{ticket}", text)
    llm = get_llm()
    raw = llm.chat(filled, max_new_tokens=20) if llm else _stub(text, filled)
    match = re.search(r"\{.*?\}", raw, flags=re.S)
    if not match:
        return None
    try:
        label = json.loads(match.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None
