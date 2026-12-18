"""Part D task 2: build the persisted Chroma collection (run this to rebuild chroma_store/)."""
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.llm import describe
from app.rag import build_index, load_corpus
from src.report import write_section

np.random.seed(42)
docs = load_corpus()
collection, vectors, embedder = build_index()
dim = vectors.shape[1]
if embedder.kind == "minilm":
    assert dim == 384
assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)

longest_text = max(len(d[1]) for d in docs)
longest_indexed = max(len(d[2]) for d in docs)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
assert all(len(splitter.split_text(d[1])) == 1 and len(splitter.split_text(d[2])) == 1 for d in docs)

query = "refund for a cancelled order"
res = collection.query(query_embeddings=embedder.encode([query]).tolist(), n_results=3, where={"category": "RF"})
filtered = [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]
print(f"collection count {collection.count()} | dim {dim} | longest {longest_text}/{longest_indexed}")
print("filtered query:", filtered)
lines = ["## 2. Retrieval index", "",
         f"Embedding path: {embedder.name}. Every document is indexed as `<doc_id>: <text>` because "
         "customers quote policy ids. Vector dimension: " + str(dim) + "; every vector has unit length "
         "(asserted within 1e-6).", "",
         f"Longest policy text: {longest_text} characters. Longest indexed string: {longest_indexed} characters. "
         "A recursive character splitter with chunk size 300 leaves all 18 documents as single chunks either "
         "way, so one document is one chunk. Splitting these short, self-contained policies would cut a rule "
         "from its conditions.", "",
         "Chroma collection created with cosine distance, so similarity is 1 minus distance. "
         f"Collection count: {collection.count()}. Metadata category is the two letters after ZPOL-.", "",
         f"Query restricted to refund policies (category RF): \"{query}\"", "",
         "| doc_id | similarity |", "|---|---|"] + [f"| {i} | {s:.4f} |" for i, s in filtered] + [""]
write_section("reports/partD_support_assistant.md", "index", lines)
print("section written")
