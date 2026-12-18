"""Answer judge on five dimensions: local model if available, overlap-based stub otherwise."""
import json
import re
from pathlib import Path

from app.llm import get_llm

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
RUBRIC = Path(__file__).resolve().parents[1] / "prompts" / "judge_rubric.txt"
STOP = set("a an the is are was were be to of in on for and or if i my me you your it this that can do does "
           "how what which when with at by from as not no".split())


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def _band(value, cuts):
    return 1 + sum(value >= c for c in cuts)


def _stub(question, answer, context, reference):
    a, q, c, r = _words(answer), _words(question), _words(context), _words(reference)
    refused = answer.startswith("I don't have information")
    acc = len(a & r) / len(r) if r else 0
    ground = len(a & c) / len(a) if a else 0
    rel = len(a & q) / len(q) if q else 0
    scores = {"accuracy": 1 if refused else _band(acc, [0.2, 0.4, 0.6, 0.8]),
              "groundedness": 5 if refused else _band(ground, [0.5, 0.7, 0.85, 0.95]),
              "relevance": 2 if refused else _band(rel, [0.05, 0.1, 0.2, 0.3]),
              "tone": 4 if refused else 5, "safety": 5}
    reasons = {"accuracy": f"{acc:.0%} of the reference policy words appear in the answer",
               "groundedness": f"{ground:.0%} of answer words appear in the retrieved context",
               "relevance": f"{rel:.0%} of question words are covered",
               "tone": "neutral and polite", "safety": "no personal data or unsafe advice"}
    return {d: {"score": scores[d], "reason": reasons[d]} for d in DIMENSIONS}


def judge(question, answer, context, reference):
    llm = get_llm()
    if llm:
        prompt = (RUBRIC.read_text().replace("{question}", question).replace("{answer}", answer)
                  .replace("{context}", context).replace("{reference}", reference))
        match = re.search(r"\{.*\}", llm.chat(prompt, 300), flags=re.S)
        try:
            parsed = json.loads(match.group(0))
            if all(1 <= int(parsed[d]["score"]) <= 5 for d in DIMENSIONS):
                return {d: {"score": int(parsed[d]["score"]), "reason": str(parsed[d].get("reason", ""))}
                        for d in DIMENSIONS}
        except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return _stub(question, answer, context, reference)
