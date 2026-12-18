from datetime import date
import re
import numpy as np
from scipy.special import softmax, entr


def chunks(doc, tokenizer):
    ids = tokenizer.encode(doc["text"], add_special_tokens=False)
    for i in range(0, len(ids), 450):
        yield dict(doc, id=f"{doc['id']}:{i}", text=tokenizer.decode(ids[i : i + 500]))
        if i + 500 >= len(ids):
            break


def eligible(docs, cutoff):
    return [d for d in docs if date.fromisoformat(d["date"]) <= date.fromisoformat(cutoff)]


def uncertainty(hits, cutoff):
    if not hits:
        return 1.0, 0.0
    p = softmax([d["logit"] for d in hits])
    entropy = entr(p).sum() / np.log(len(p)) if len(p) > 1 else 0.0
    ages = [(date.fromisoformat(cutoff) - date.fromisoformat(d["date"])).days for d in hits]
    return float(entropy), float(np.clip(2 - np.array(ages) / 91, 0, 1).mean())


class Retriever:
    def __init__(self, docs):
        from sentence_transformers import SentenceTransformer, CrossEncoder

        self.encoder = SentenceTransformer("BAAI/bge-large-en-v1.5")
        self.rank = CrossEncoder("BAAI/bge-reranker-large")
        self.docs = docs
        if len({d["id"] for d in docs}) != len(docs):
            raise ValueError("Duplicate evidence ID")
        self.emb = self.encoder.encode([d["text"] for d in docs], normalize_embeddings=True)

    def search(self, query, cutoff):
        import torch
        from rank_bm25 import BM25Okapi

        idx = [i for i, d in enumerate(self.docs) if d["date"] <= cutoff]
        docs = eligible(self.docs, cutoff)
        if not docs:
            return []

        def words(s):
            return re.findall(r"\w+", s.lower())

        def scale(x):
            return (x - x.min()) / (np.ptp(x) + 1e-9)

        bm = BM25Okapi([words(d["text"]) for d in docs]).get_scores(words(query))
        dense = self.emb[idx] @ self.encoder.encode(query, normalize_embeddings=True)
        top = np.argsort(-(0.35 * scale(bm) + 0.65 * scale(dense)))[:20]
        logits = self.rank.predict(
            [(query, docs[i]["text"]) for i in top], activation_fn=torch.nn.Identity()
        )
        return [dict(docs[top[j]], logit=float(logits[j])) for j in np.argsort(-logits)[:6]]


class NLI:
    def __init__(self):
        from transformers import pipeline

        self.model = pipeline(
            "text-classification",
            model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        )

    def __call__(self, a, b, label):
        scores = self.model(
            {"text": a, "text_pair": b}, top_k=None, truncation=True, max_length=512
        )
        return next(s["score"] for s in scores if s["label"].lower().startswith(label))
