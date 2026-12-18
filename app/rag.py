"""Retrieval index, four retrievers, and grounded answers (Part D tasks 2 to 4)."""
import json
import re
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from app.llm import get_embedder, get_llm, get_reranker

ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = ROOT / "chroma_store"
CONFIG_PATH = ROOT / "data" / "rag_config.json"
REFUSAL = "I don't have information about that. Please contact support."
COLLECTION = "help_center"


def load_corpus():
    docs = json.load(open(ROOT / "data" / "help_center.json"))
    return [(d["doc_id"], d["text"], f"{d['doc_id']}: {d['text']}") for d in docs]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def config():
    cfg = {"retriever": "hybrid", "threshold": 0.30}
    if CONFIG_PATH.exists():
        cfg.update(json.load(open(CONFIG_PATH)))
    return cfg


def save_config(**values):
    cfg = config()
    cfg.update(values)
    json.dump(cfg, open(CONFIG_PATH, "w"), indent=1)


def _client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))


def build_index():
    """Embed every '<doc_id>: <text>' string and store it in a cosine Chroma collection."""
    docs = load_corpus()
    texts = [d[2] for d in docs]
    embedder = get_embedder(texts)
    vectors = embedder.encode(texts)
    assert np.all(np.abs(np.linalg.norm(vectors, axis=1) - 1) < 1e-6), "vectors are not unit length"
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    collection.add(ids=[d[0] for d in docs], embeddings=vectors.tolist(), documents=texts,
                   metadatas=[{"category": d[0].split("-")[1]} for d in docs])
    return collection, vectors, embedder


class Retrieval:
    def __init__(self):
        self.docs = load_corpus()
        self.texts = {d[0]: d[1] for d in self.docs}
        self.embedder = get_embedder([d[2] for d in self.docs])
        self.bm25 = BM25Okapi([tokenize(d[2]) for d in self.docs])
        self.collection = _client().get_collection(COLLECTION)

    def dense(self, query, k=10, where=None):
        """Return [(doc_id, cosine similarity)], best first; similarity = 1 - cosine distance."""
        vector = self.embedder.encode([query])[0]
        if not np.linalg.norm(vector):
            return []
        res = self.collection.query(query_embeddings=[vector.tolist()], n_results=k, where=where)
        return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def keyword(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [(self.docs[i][0], float(scores[i])) for i in order[:k] if scores[i] > 0]

    def hybrid(self, query, k=10, rrf_k=60):
        fused = {}
        for ranking in (self.dense(query, 10), self.keyword(query, 10)):
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (rrf_k + rank)
        return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:k]

    def reranked(self, query, k=10):
        candidates = self.hybrid(query, 10)
        model = get_reranker()
        if model is None or not candidates:
            return candidates[:k]
        pairs = [(query, f"{d}: {self.texts[d]}") for d, _ in candidates]
        scores = model.predict(pairs)
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        return [(candidates[i][0], float(scores[i])) for i in order][:k]

    def search(self, query, method, k=10):
        return {"dense": self.dense, "bm25": self.keyword, "hybrid": self.hybrid,
                "reranked": self.reranked}[method](query, k)


def _stub_answer(hits, texts):
    return texts[hits[0][0]] if hits else REFUSAL


def answer(question, retrieval=None, threshold=None):
    """Grounded answer: refuse below the similarity threshold, otherwise answer from retrieved policies."""
    cfg = config()
    threshold = cfg["threshold"] if threshold is None else threshold
    try:
        retrieval = retrieval or Retrieval()
        dense = retrieval.dense(question, 1)
    except Exception:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": 0.0}
    top = dense[0][1] if dense else 0.0
    if top < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top}
    hits = retrieval.search(question, cfg["retriever"], 3)
    context = "\n".join(f"{d}: {retrieval.texts[d]}" for d, _ in hits)
    template = (ROOT / "prompts" / "rag_answer.txt").read_text()
    llm = get_llm()
    text = (llm.chat(template.replace("{context}", context).replace("{question}", question), 120).strip()
            if llm else _stub_answer(hits, retrieval.texts))
    return {"answer": text or REFUSAL, "refused": False, "sources": [d for d, _ in hits], "top_similarity": top}
