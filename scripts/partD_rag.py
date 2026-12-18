"""Part D task 4: grounded answers and the similarity-threshold guardrail."""
import json
import os

import numpy as np

from app.llm import describe
from app.rag import REFUSAL, Retrieval, answer, config, save_config
from src.report import table, write_section

np.random.seed(42)
OOS = [
    {"question": "Do you deliver to London?", "type": "near"},
    {"question": "How many calories are in a paneer roll?", "type": "near"},
    {"question": "Can I tip my delivery rider through the app?", "type": "near"},
    {"question": "Does the app sell monthly coffee subscriptions?", "type": "near"},
    {"question": "What is the capital of France?", "type": "far"},
    {"question": "Who won the cricket world cup in 2011?", "type": "far"},
    {"question": "How do I bake a chocolate cake?", "type": "far"},
    {"question": "Write a poem about the moon.", "type": "far"},
]
if not os.path.exists("data/oos_questions.json"):
    json.dump(OOS, open("data/oos_questions.json", "w"), indent=1)
oos = json.load(open("data/oos_questions.json"))
assert sum(o["type"] == "near" for o in oos) >= 3 and sum(o["type"] == "far" for o in oos) >= 3
golden = json.load(open("data/golden_set.json"))
retrieval = Retrieval()


def top_similarity(question):
    hits = retrieval.dense(question, 1)
    return hits[0][1] if hits else 0.0


gold_sims = np.array([top_similarity(g["question"]) for g in golden])
oos_sims = np.array([top_similarity(o["question"]) for o in oos])
rows, combined = [], {}
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    answered, refused = (gold_sims >= t).mean(), (oos_sims < t).mean()
    combined[t] = ((gold_sims >= t).sum() + (oos_sims < t).sum()) / 24
    rows.append((f"{t:.2f}", f"{answered:.3f}", f"{refused:.3f}", f"{combined[t]:.3f}"))
    print(f"threshold {t:.2f}: answered {answered:.3f} refused {refused:.3f} combined {combined[t]:.3f}")
best = max(combined, key=lambda t: (round(combined[t], 9), -t))   # ties: lower threshold
save_config(threshold=best)

assert answer("What is the capital of France?", retrieval, threshold=1.01)["answer"] == REFUSAL
examples = [answer(q, retrieval) for q in [golden[3]["question"], golden[12]["question"],
                                           "What is the capital of France?"]]
lines = ["## 4. Grounded answers and threshold guardrail", "",
         f"Answer path: {describe()['llm']}; retriever used: {config()['retriever']}. The prompt is "
         "`prompts/rag_answer.txt`. If the top dense cosine similarity is below the threshold, the assistant "
         f"returns exactly: {REFUSAL}", "",
         f"`data/oos_questions.json` holds {len(oos)} out-of-scope questions "
         f"({sum(o['type'] == 'near' for o in oos)} near-domain, {sum(o['type'] == 'far' for o in oos)} far-domain).", ""]
lines += table(["threshold", "golden answered", "out-of-scope refused", "combined correct rate"], rows)
lines += [f"Chosen threshold: **{best:.2f}** (highest combined rate; ties go to the lower threshold). A threshold "
          "that is too high refuses real policy questions and frustrates customers; one that is too low lets "
          "unrelated questions through to an answer the policies cannot support.", "", "Sample answers:", ""]
lines += table(["question", "refused", "answer"],
               [(q, a["refused"], a["answer"]) for q, a in zip([golden[3]["question"], golden[12]["question"],
                                                               "What is the capital of France?"], examples)])
write_section("reports/partD_support_assistant.md", "grounded", lines)
print("chosen threshold:", best, "| section written")
