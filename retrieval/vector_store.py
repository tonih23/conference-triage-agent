"""
Vector store wrapper around ChromaDB.

The interface (add, query) is intentionally minimal so that swapping
the backend to Elasticsearch in production is a small change. In
Elasticsearch this would become an index with a dense_vector field
plus a script_score query for similarity.
"""

from pathlib import Path
from typing import List, Dict, Any
import chromadb

DATA_DIR = Path(__file__).parent.parent / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "conference_sessions"


class VectorStore:
    """Persistent vector store backed by ChromaDB."""

    def __init__(self):
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    def reset_collection(self):
        """Delete and recreate. Used by ingest.py before bulk load."""
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        return self.client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine similarity, the right metric for normalized embeddings
        )

    def get_collection(self):
        return self.client.get_collection(COLLECTION_NAME)

    def add(
        self,
        ids: List[str],
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
    ):
        """Bulk insert. Caller is responsible for batching to respect API limits."""
        col = self.get_collection()
        col.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)

    def query_by_embedding(
        self,
        query_embedding: List[float],
        n_results: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Return top-N most similar documents.

        Returns list of dicts: {id, document, metadata, distance}
        """
        col = self.get_collection()
        result = col.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )
        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]

        return [
            {"id": i, "document": d, "metadata": m, "distance": dist}
            for i, d, m, dist in zip(ids, docs, metas, dists)
        ]
