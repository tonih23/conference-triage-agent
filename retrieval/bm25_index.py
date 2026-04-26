"""
BM25 keyword index using rank-bm25.

Why this exists alongside the vector store:

Vector embeddings are great at semantic intent ("complement-mediated nephropathy")
but bad at exact keyword matches ("NCT05566795", "BRAF V600E", trial codes,
gene names, drug brand names). BM25 handles those perfectly.

Combining both via Reciprocal Rank Fusion (see hybrid.py) gives much
better retrieval than either alone. This is what production systems
do, including Elasticsearch with dense_vector + match queries combined.
"""

import pickle
import re
from pathlib import Path
from typing import List, Tuple
from rank_bm25 import BM25Okapi

DATA_DIR = Path(__file__).parent.parent / "data"
BM25_PATH = DATA_DIR / "bm25_index.pkl"
DOCS_PATH = DATA_DIR / "bm25_docs.pkl"

# Simple tokenizer: lowercase, split on non-alphanumeric, drop very short tokens
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1]


class BM25Index:
    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.doc_ids: List[str] = []

    def build(self, doc_ids: List[str], documents: List[str]):
        """Build the index from raw text. Tokenizes, fits BM25, stores."""
        tokenized = [tokenize(d) for d in documents]
        self.bm25 = BM25Okapi(tokenized)
        self.doc_ids = doc_ids

    def save(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(BM25_PATH, "wb") as f:
            pickle.dump(self.bm25, f)
        with open(DOCS_PATH, "wb") as f:
            pickle.dump(self.doc_ids, f)

    def load(self):
        with open(BM25_PATH, "rb") as f:
            self.bm25 = pickle.load(f)
        with open(DOCS_PATH, "rb") as f:
            self.doc_ids = pickle.load(f)

    def search(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """Return top-k (doc_id, score) tuples sorted by score desc."""
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built or loaded.")
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(zip(self.doc_ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:k]
