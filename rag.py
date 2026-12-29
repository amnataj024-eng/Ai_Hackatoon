import glob
import os
import chromadb
from chromadb.utils import embedding_functions

CATEGORIES = [
    "Delivery",
    "Product Defect",
    "Billing",
    "Order Fulfillment",
    "Positive Feedback",
]


def chunk_text(text, size=450, overlap=70):
    chunks, i = [], 0
    while i < len(text):
        part = text[i : i + size].strip()
        if part:
            chunks.append(part)
        i += max(1, size - overlap)
    return chunks


class PolicyRAG:
    def __init__(self, kb_dir="data/Knowledge_Base", persist_dir="./chroma_store"):
        client = chromadb.PersistentClient(path=persist_dir)
        emb = embedding_functions.DefaultEmbeddingFunction()
        self.col = client.get_or_create_collection(name="policies", embedding_function=emb)
        if self.col.count() == 0:
            self._load_kb(kb_dir)

    def _load_kb(self, kb_dir):
        docs, ids, metas = [], [], []
        for path in sorted(glob.glob(os.path.join(kb_dir, "*.txt"))):
            name = os.path.basename(path)
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            for idx, ch in enumerate(chunk_text(text)):
                docs.append(ch)
                ids.append(f"{name}_{idx}")
                metas.append({"source": name, "chunk": idx})
        if docs:
            self.col.add(documents=docs, ids=ids, metadatas=metas)

    def search(self, query, k=3):
        res = self.col.query(query_texts=[query], n_results=k)
        out = []
        for doc, meta, dist in zip(
            res.get("documents", [[]])[0],
            res.get("metadatas", [[]])[0],
            res.get("distances", [[]])[0],
        ):
            out.append({"source": meta["source"], "text": doc, "distance": float(dist)})
        return out