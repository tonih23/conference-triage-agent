"""
Ingestion pipeline: reads sessions from SQLite, builds the vector store
and the BM25 index.

Run once after build_dataset.py. Idempotent (drops and recreates indexes).
"""

import os
import sqlite3
import time
from pathlib import Path
from dotenv import load_dotenv

# Load API key from conference_agent/.env (the canonical place per ADK convention)
load_dotenv(Path(__file__).parent / "conference_agent" / ".env")

from retrieval.embeddings import embed_documents
from retrieval.vector_store import VectorStore
from retrieval.bm25_index import BM25Index

DB_PATH = Path(__file__).parent / "data" / "sessions.db"

# Embedding API has rate limits; batch size of 100 is well under any limit
# but big enough to be efficient.
BATCH_SIZE = 20


def fetch_sessions():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT session_id, title, abstract, track, session_type, phase, day FROM sessions"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def build_indexable_text(s: dict) -> str:
    """
    Concatenate fields in a way that helps both vector and BM25 retrieval.

    Including the track and type in the text gives BM25 useful tokens and
    grounds the embedding in the session's domain.
    """
    return (
        f"{s['title']}\n"
        f"Track: {s['track']}. Type: {s['session_type']}. Phase: {s.get('phase', 'N/A')}.\n"
        f"{s['abstract']}"
    )


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY not set. Put it in conference_agent/.env"
        )

    sessions = fetch_sessions()
    print(f"Loaded {len(sessions)} sessions from SQLite")

    # Prepare text once for both indexes
    ids = [s["session_id"] for s in sessions]
    docs = [build_indexable_text(s) for s in sessions]
    metas = [
        {
            "track": s["track"],
            "session_type": s["session_type"],
            "phase": s.get("phase") or "N/A",
            "day": s["day"],
        }
        for s in sessions
    ]

    # ---- BM25 (cheap, in-process) ----
    print("Building BM25 index...")
    bm25 = BM25Index()
    bm25.build(ids, docs)
    bm25.save()
    print(f"  BM25 index saved with {len(ids)} documents")

    # ---- Vector store (expensive: embeds via API) ----
    print("Building vector store...")
    vstore = VectorStore()
    vstore.reset_collection()

    total = len(docs)
    for start in range(0, total, BATCH_SIZE):
        batch_ids = ids[start:start + BATCH_SIZE]
        batch_docs = docs[start:start + BATCH_SIZE]
        batch_metas = metas[start:start + BATCH_SIZE]

        print(f"  Embedding batch {start // BATCH_SIZE + 1} of {(total + BATCH_SIZE - 1) // BATCH_SIZE}...")
        try:
            embeddings = embed_documents(batch_docs)
        except Exception as e:
            print(f"\n  ERROR embedding batch: {e}")
            print(f"\n  Common causes:")
            print(f"    - GOOGLE_API_KEY is invalid or empty")
            print(f"    - API quota exceeded (free tier is generous, this is rare on first run)")
            print(f"    - Network connectivity")
            print(f"\n  Fix the issue and re-run python ingest.py")
            raise
        vstore.add(
            ids=batch_ids,
            documents=batch_docs,
            embeddings=embeddings,
            metadatas=batch_metas,
        )
        # Tiny pause between batches to be polite with the API
        time.sleep(15)

    print(f"\nIndexed {total} sessions in ChromaDB")
    print("Done. You can now run the agent.")


if __name__ == "__main__":
    main()
