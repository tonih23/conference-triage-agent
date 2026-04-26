"""
Wrapper around Google text embeddings.

Uses gemini-embedding-001, the current GA embedding model from Google
(text-embedding-004 was deprecated on January 14, 2026 and removed).

The free-tier rate limit for this model is 100 requests/minute.
We respect that in ingest.py via small batches + sleep.

Important: this model supports task_type. Using the right one
(RETRIEVAL_DOCUMENT for indexing, RETRIEVAL_QUERY for searching) gives
measurably better results than the generic SEMANTIC_SIMILARITY mode.
"""

import os
from typing import List
from google import genai
from google.genai import types

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768  # reduced from default 3072 via Matryoshka truncation


def _client() -> genai.Client:
    """Get a Gemini client. Reads GOOGLE_API_KEY from env automatically."""
    return genai.Client()


def embed_documents(texts: List[str]) -> List[List[float]]:
    """
    Embed a batch of documents for indexing.

    Uses task_type=RETRIEVAL_DOCUMENT, which the model is specifically tuned for.
    """
    if not texts:
        return []

    client = _client()
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return [e.values for e in result.embeddings]


def embed_query(text: str) -> List[float]:
    """
    Embed a single user query for searching.

    Uses task_type=RETRIEVAL_QUERY. The asymmetry vs RETRIEVAL_DOCUMENT
    is what makes the dual-encoder approach work well.
    """
    client = _client()
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return result.embeddings[0].values