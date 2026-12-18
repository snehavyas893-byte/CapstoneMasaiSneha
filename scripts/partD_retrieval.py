"""Part D task 3: dense, BM25, hybrid and re-ranked retrieval on the 16 golden questions."""
import json
import re

import numpy as np

from app.llm import describe
from app.rag import Retrieval, save_config
from src.report import table, write_section

np.random.seed(42)
golden = json.load(open("data/golden_set.json"))
retrieval = Retrieval()
NAMES = {"dense": "(a) dense", "bm25": "(b) BM25", "hybrid": "(c) hybrid RRF", "reranked": "(d) re-ranked"}
ranks = {m: [] for m in NAMES}
for g in golden:
    for m in NAMES:
        ids = [d for d, _ in retrieval.search(g["question"], m, 10)]
        ranks[m].append(ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None)
rows = [(i + 1, g["question"], g["expected_doc_id"], *[ranks[m][i] or "miss" for m in NAMES])
        for i, g in enumerate(golden)]
hit3 = {m: np.mean([r is not None and r <= 3 for r in ranks[m]]) for m in NAMES}
mrr = {m: np.mean([1 / r if r else 0 for r in ranks[m]]) for m in NAMES}
for m in NAMES:
    print(f"{NAMES[m]}: Hit@3 {hit3[m]:.3f} MRR {mrr[m]:.3f}")
best = max(NAMES, key=lambda m: (round(mrr[m], 6), round(hit3[m], 6), -list(NAMES).index(m)))
save_config(retriever=best)

STOP = set("a an the is are was were be to of in on for and or if i my me you your it this that can do does how "
           "what which when with at by from as not no".split())
words = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP}
poor = [i for i in range(16) if any(ranks[m][i] is None or ranks[m][i] > 3 for m in NAMES)]
if len(poor) < 2:
    poor = sorted(range(16), key=lambda i: -max(ranks[m][i] or 99 for m in NAMES))[:2]
analysis = []
for i in poor[:4]:
    g = golden[i]
    doc = retrieval.texts[g["expected_doc_id"]]
    shared = sorted(words(g["question"]) & words(f"{g['expected_doc_id']}: {doc}"))
    good = [NAMES[m] for m in NAMES if ranks[m][i] and ranks[m][i] <= 3]
    weak = [NAMES[m] for m in NAMES if m not in {k for k in NAMES if NAMES[k] in good}]
    cause = ("vocabulary mismatch: the question and policy share no content words" if not shared else
             f"the shared terms ({', '.join(shared)}) are few or common, so the policy is outranked")
    fix = (f"{', '.join(good)} place it in the top 3." if good else
           "no retriever fixes it; a query rewrite or an alias list (for example mapping 'partner' to 'rider') would fix it")
    analysis.append(f"- Question {i + 1} ({g['question']}): ranks {', '.join(f'{NAMES[m]} {ranks[m][i] or 'miss'}' for m in NAMES)}. "
                    f"Cause: {cause}. {fix}")
lines = ["## 3. Retrieval strategies", "",
         f"Dense path: {describe()['embeddings']}; re-ranker: {describe()['reranker']}. BM25 tokens come from "
         "`re.findall(r\"[a-z0-9]+\", text.lower())`, so ZPOL-GC-04 becomes zpol, gc, 04. Hybrid uses reciprocal "
         "rank fusion with k = 60 over the top 10 of each list. Ranks are positions of the expected document "
         "in the top 10.", ""]
lines += table(["#", "question", "expected", *NAMES.values()], rows)
lines += table(["retriever", "Hit Rate at 3", "MRR"], [(NAMES[m], f"{hit3[m]:.3f}", f"{mrr[m]:.3f}") for m in NAMES])
lines += [f"Best retriever by MRR: {NAMES[best]}; it is used by `answer()`.", "", "Failure analysis:", ""] + analysis + [""]
write_section("reports/partD_support_assistant.md", "retrieval", lines)
print("best retriever:", best, "| section written")
