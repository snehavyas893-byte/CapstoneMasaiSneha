"""Part D task 6: evaluate the assistant with a judge, a failure table and your own grades."""
import json
import os

import numpy as np

from app.judge import DIMENSIONS, judge
from app.llm import describe
from app.rag import Retrieval, answer, config
from src.report import table, write_section

np.random.seed(42)
golden = json.load(open("data/golden_set.json"))
retrieval = Retrieval()
cfg = config()
rows, scores, answers = [], {d: [] for d in DIMENSIONS}, []
for g in golden:
    result = answer(g["question"], retrieval)
    ids = [d for d, _ in retrieval.search(g["question"], cfg["retriever"], 10)]
    hit3 = g["expected_doc_id"] in ids[:3]
    context = "\n".join(f"{d}: {retrieval.texts[d]}" for d in result["sources"])
    verdict = judge(g["question"], result["answer"], context, retrieval.texts[g["expected_doc_id"]])
    for d in DIMENSIONS:
        scores[d].append(verdict[d]["score"])
    answers.append((g["question"], result["answer"], verdict["accuracy"]["score"]))
    rows.append((g["question"], "yes" if hit3 else "no", "refused" if result["refused"] else "answered",
                 verdict["accuracy"]["score"]))
means = {d: np.mean(v) for d, v in scores.items()}
print({d: round(float(m), 2) for d, m in means.items()})

PATH = "data/human_grades.json"
if not os.path.exists(PATH):
    picked = answers[::2]
    json.dump([{"question": q, "answer": a, "your_accuracy_1_to_5": None} for q, a, _ in picked],
              open(PATH, "w"), indent=1)
human = json.load(open(PATH))
judge_by_question = {q: s for q, _, s in answers}
lines = ["## 6. Evaluation of the assistant", "",
         f"Judge path: {describe()['llm']} (overlap-based stub when the model is the stub). Rubric: "
         "`prompts/judge_rubric.txt`. Mean score per dimension over the 16 golden questions:", ""]
lines += table(["dimension", "mean score (1 to 5)"], [(d, f"{means[d]:.2f}") for d in DIMENSIONS])
lines += ["Component-wise failure table (a poor answer can be traced to the stage that failed):", ""]
lines += table(["question", "retrieval hit at 3", "threshold guardrail", "judge accuracy"], rows)
grades = [(h["question"], h["your_accuracy_1_to_5"]) for h in human]
if all(isinstance(g, (int, float)) for _, g in grades):
    diffs = [abs(g - judge_by_question[q]) for q, g in grades]
    lines += [f"Human versus judge on {len(diffs)} answers: mean absolute difference {np.mean(diffs):.2f}; "
              f"share within one point {np.mean([d <= 1 for d in diffs]):.0%}.", ""]
    print("human comparison:", round(float(np.mean(diffs)), 2))
else:
    lines += ["Human grading is pending: fill `your_accuracy_1_to_5` in data/human_grades.json and rerun.", ""]
    print("human grading pending: edit data/human_grades.json")
write_section("reports/partD_support_assistant.md", "evaluation", lines)
print("section written")
