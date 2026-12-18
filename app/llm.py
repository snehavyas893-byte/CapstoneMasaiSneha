"""Model backends for Part D. Real local models are used when they load; otherwise free stand-ins.

Set PARTD_BACKEND=stub to skip every model download and use the stand-ins.
"""
import os

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def real_models_allowed():
    return os.environ.get("PARTD_BACKEND", "auto") != "stub"


class Embedder:
    def __init__(self, corpus):
        self.kind, self.name = "tfidf", "TF-IDF + cosine (stand-in for dense embeddings)"
        if real_models_allowed():
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(EMBED_MODEL)
                self.kind, self.name = "minilm", EMBED_MODEL
            except Exception as err:
                print(f"[embedder] using TF-IDF instead ({type(err).__name__})")
        if self.kind == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(token_pattern=r"[a-z0-9]+", stop_words="english").fit(corpus)

    def encode(self, texts):
        texts = list(texts)
        if self.kind == "minilm":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=float)
        return self.vectorizer.transform(texts).toarray()


_state = {}


def get_embedder(corpus):
    if "embedder" not in _state:
        _state["embedder"] = Embedder(corpus)
    return _state["embedder"]


def get_reranker():
    """A cross-encoder, or None when it cannot be loaded (row (d) then equals row (c))."""
    if "reranker" not in _state:
        _state["reranker"] = None
        if real_models_allowed():
            try:
                from sentence_transformers import CrossEncoder
                _state["reranker"] = CrossEncoder(RERANK_MODEL)
            except Exception as err:
                print(f"[reranker] not available ({type(err).__name__}); row (d) will equal row (c)")
    return _state["reranker"]


class LocalLLM:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype=torch.float32)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=torch.float32)
        self.model.eval()

    def chat(self, prompt, max_new_tokens=60):
        messages = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def get_llm():
    """The local language model, or None when the deterministic stub should be used."""
    if "llm" not in _state:
        _state["llm"] = None
        if real_models_allowed():
            try:
                _state["llm"] = LocalLLM()
            except Exception as err:
                print(f"[llm] using the deterministic stub ({type(err).__name__})")
    return _state["llm"]


def describe():
    return {"embeddings": _state["embedder"].name if "embedder" in _state else "not loaded",
            "reranker": RERANK_MODEL if _state.get("reranker") else "none (row d = row c)",
            "llm": LLM_MODEL if _state.get("llm") else "deterministic stub"}
