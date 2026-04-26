"""
Hybrid retrieval: BM25 + Vector + Reciprocal Rank Fusion + LLM Reranking.

This is the production retrieval pattern that actually works well.
A single vector search is rarely enough. Here's why each layer exists:

1. BM25 (sparse / keyword)
   Catches exact tokens: drug names, gene symbols, NCT IDs, abbreviations.
   Embedding models often miss these because they map them to nearby
   but not identical points in vector space.

2. Vector search (dense / semantic)
   Catches paraphrases and intent: "complement-mediated nephropathies"
   matches abstracts about "C3 glomerulopathy" even without lexical overlap.

3. Reciprocal Rank Fusion (RRF)
   Combines the two ranked lists without needing to calibrate scores.
   Each retriever might score on different scales, so we use rank position
   only. Formula: score(d) = sum over retrievers of 1 / (k + rank_r(d))
   Reference: Cormack et al. 2009.

4. LLM reranker (cross-encoder style)
   The fast retrievers above produce a candidate set of ~20 docs. We then
   ask a cheap, fast LLM (Gemini Flash) to rerank them by directly reading
   each doc against the query. This is slow per doc but only runs on 20.
   It's what gets us from "good top-10" to "great top-3".

In production we'd swap the LLM reranker for a dedicated cross-encoder model
deployed on Vertex AI (e.g., a fine-tuned BGE-reranker or Cohere rerank API),
which is faster and more deterministic. But for a demo this works great.
"""

from typing import List, Dict, Any
from google import genai
from google.genai import types

from retrieval.embeddings import embed_query
from retrieval.vector_store import VectorStore
from retrieval.bm25_index import BM25Index
from retrieval.sql_filter import get_sessions_by_ids


# RRF parameter. 60 is the standard default from the original paper.
# Lower values give more weight to top-ranked items, higher values smooth more.
RRF_K = 60


def reciprocal_rank_fusion(
    rankings: List[List[str]],
    k: int = RRF_K,
) -> List[tuple]:
    """
    Combine multiple ranked lists of doc IDs into one fused ranking.

    Args:
        rankings: list of ranked lists, each a list of doc IDs in rank order.
        k: smoothing constant.

    Returns:
        list of (doc_id, fused_score) sorted by score descending.
    """
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# Cached singletons. Loading the BM25 index from pickle is cheap but
# we don't want to do it on every search.
_vector_store: VectorStore | None = None
_bm25: BM25Index | None = None


def _get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


def _get_bm25() -> BM25Index:
    global _bm25
    if _bm25 is None:
        _bm25 = BM25Index()
        _bm25.load()
    return _bm25


def _llm_rerank(
    query: str,
    candidates: List[Dict[str, Any]],
    top_n: int,
) -> List[Dict[str, Any]]:
    """
    Ask Gemini Flash to rank candidates by relevance to the query.

    We send all candidates in a single prompt and ask for a ranked list of IDs.
    This is much cheaper than per-doc cross-encoder scoring and good enough
    for ~20 candidates.
    """
    if not candidates:
        return []

    # Build a compact, numbered list of candidates for the LLM
    items = []
    for i, c in enumerate(candidates):
        items.append(
            f"[{i}] {c['title']}\n"
            f"    Track: {c['track']} | Type: {c['session_type']} | Phase: {c.get('phase', 'N/A')}\n"
            f"    {c['abstract'][:300]}..."
        )
    items_text = "\n\n".join(items)

    prompt = f"""You are a medical conference triage assistant. Given a user query and a list of candidate sessions, rank the candidates by how relevant each one is to the query.

USER QUERY:
{query}

CANDIDATE SESSIONS:
{items_text}

Return ONLY a comma-separated list of candidate indices, ordered from most relevant to least relevant. Include the top {top_n} only. Do not include any other text, explanation, or formatting.

Example output: 5,12,0,7,3
"""

    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=200,
        ),
    )
    text = (response.text or "").strip()

    # Parse the comma-separated indices defensively
    try:
        indices = [int(x.strip()) for x in text.split(",") if x.strip().isdigit()]
        indices = [i for i in indices if 0 <= i < len(candidates)]
    except Exception:
        # If parsing fails, fall back to original order
        indices = list(range(min(top_n, len(candidates))))

    # Deduplicate while preserving order, take top_n
    seen = set()
    final_indices = []
    for i in indices:
        if i not in seen:
            seen.add(i)
            final_indices.append(i)
        if len(final_indices) >= top_n:
            break

    return [candidates[i] for i in final_indices]


def hybrid_search(
    query: str,
    top_n: int = 5,
    candidate_pool: int = 15,
    rerank: bool = True,
) -> List[Dict[str, Any]]:
    """
    Run hybrid retrieval over the conference sessions.

    Pipeline:
      1. BM25 search    → top candidate_pool by keyword
      2. Vector search  → top candidate_pool by semantic similarity
      3. RRF fusion     → merge into a single ranked list
      4. LLM rerank     → keep top_n with reasoning over full text

    Args:
        query: natural language user question.
        top_n: how many results to return.
        candidate_pool: how many candidates each retriever produces.
        rerank: if False, skip the LLM rerank (faster but lower quality).

    Returns:
        list of session dicts (full records from SQLite), sorted by relevance.
    """
    # Stage 1: BM25
    bm25 = _get_bm25()
    bm25_hits = bm25.search(query, k=candidate_pool)
    bm25_ids = [doc_id for doc_id, _ in bm25_hits]

    # Stage 2: Vector
    query_vec = embed_query(query)
    vstore = _get_vector_store()
    vector_hits = vstore.query_by_embedding(query_vec, n_results=candidate_pool)
    vector_ids = [h["id"] for h in vector_hits]

    # Stage 3: RRF
    fused = reciprocal_rank_fusion([bm25_ids, vector_ids])
    fused_ids = [doc_id for doc_id, _ in fused[:candidate_pool]]

    # Hydrate from SQLite to get full records (title + abstract + metadata)
    candidates = get_sessions_by_ids(fused_ids)
    if not candidates:
        return []

    # Deduplicate by title (the synthetic dataset has some repeated templates;
    # in production with real abstracts this would not be needed).
    seen_titles = set()
    deduped = []
    for c in candidates:
        if c["title"] not in seen_titles:
            seen_titles.add(c["title"])
            deduped.append(c)
    candidates = deduped

    # Stage 4: optional LLM rerank
    if rerank and len(candidates) > top_n:
        return _llm_rerank(query, candidates, top_n=top_n)
    return candidates[:top_n]
