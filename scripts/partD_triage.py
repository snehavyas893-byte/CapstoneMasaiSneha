"""Part D task 1: zero-shot versus few-shot ticket triage on the same 100 tickets."""
import numpy as np
import pandas as pd

from app.llm import describe, get_llm
from app.triage import LABELS, classify_ticket
from src.report import table, write_section

np.random.seed(42)
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)
sample_texts = set(sample["text"])

HEAD = ("Role: You are a customer-support ticket classifier for a food-delivery app.\n"
        "Task: read the ticket and choose the one category that fits it best.\n"
        f"Allowed labels: {', '.join(LABELS)}\n"
        "Constraints: choose exactly one label and do not explain.\n"
        'Output format: JSON with one key, for example {"category": "refund"}\n')
examples = []
for label in LABELS:
    unused = sorted(set(tickets.loc[tickets.category == label, "text"]) - sample_texts)
    assert len(unused) >= 11, f"too few unused texts for {label}"
    examples.append((unused[0], label))
assert not {t for t, _ in examples} & sample_texts   # disjoint by text, not by ticket_id
shots = "\nExamples:\n" + "".join(f'Ticket: {t}\nAnswer: {{"category": "{c}"}}\n\n' for t, c in examples)
TAIL = "\nTicket: {ticket}\nAnswer:"
open("prompts/triage_zero_shot.txt", "w").write(HEAD + TAIL + "\n")
open("prompts/triage_few_shot.txt", "w").write(HEAD + shots.rstrip("\n") + "\n" + TAIL + "\n")

results = {}
for name in ["zero_shot", "few_shot"]:
    prompt = open(f"prompts/triage_{name}.txt").read()
    results[name] = [classify_ticket(t, prompt) for t in sample["text"]]

lines = ["## 1. Ticket triage", "", f"Model path: {describe()['llm']}. Both prompts run on the same 100 tickets "
         "(`tickets.sample(100, random_state=42)`). The six few-shot examples are checked by text and none "
         "occurs in the sample. An unparsable or invalid output counts as an error.", ""]
truth = list(sample["category"])
accuracy = {}
for name, preds in results.items():
    correct = [p == t for p, t in zip(preds, truth)]
    invalid = sum(p is None for p in preds)
    accuracy[name] = np.mean(correct)
    matrix = pd.DataFrame(0, index=LABELS, columns=LABELS + ["invalid"])
    for t, p in zip(truth, preds):
        matrix.loc[t, p or "invalid"] += 1
    rows = []
    for label in LABELS:
        predicted = sum(p == label for p in preds)
        tp = matrix.loc[label, label]
        rows.append((label, f"{tp / predicted:.3f}" if predicted else "n/a", f"{tp / matrix.loc[label].sum():.3f}"))
    print(f"{name}: accuracy {accuracy[name]:.2f}, invalid {invalid}")
    lines += [f"### {name.replace('_', '-')}", "",
              f"Accuracy {accuracy[name]:.3f}; invalid-output rate {invalid / 100:.2f} ({invalid} of 100).", ""]
    lines += table(["label", "precision", "recall"], rows)
    lines += table(["true \\ predicted"] + list(matrix.columns), [(i, *matrix.loc[i]) for i in matrix.index])
zero, few = results["zero_shot"], results["few_shot"]
fixed = sum(f == t and z != t for z, f, t in zip(zero, few, truth))
broke = sum(z == t and f != t for z, f, t in zip(zero, few, truth))
lines += [f"What the examples changed: few-shot accuracy is {accuracy['few_shot']:.2f} against "
          f"{accuracy['zero_shot']:.2f} for zero-shot. The examples fixed {fixed} tickets and broke {broke}. "
          "Few-shot examples show the model the exact label wording and output format.", ""]
write_section("reports/partD_support_assistant.md", "triage", lines)
print("section written")
