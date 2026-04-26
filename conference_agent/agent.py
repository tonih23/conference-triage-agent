"""
Conference Triage Agent - root_agent definition for Google ADK.

Tool design philosophy (this is the conversation point with Anastasiia):

    Three tools, three patterns. Not every subproblem needs an LLM.

    1. hybrid_search_sessions
       Uses embeddings + reranker. Pattern: semantic intent matters,
       no exact match expected. This is where AI earns its keep.

    2. filter_sessions_by_metadata
       Pure SQL. No LLM, no embeddings. Filtering by track/day/phase is
       a deterministic predicate. Throwing an LLM at this would be slower,
       more expensive, and less reliable.

    3. summarize_for_role
       LLM-only. Adapting tone, emphasis, and language to a target reader's
       role IS reasoning over text. No retrieval needed because the input
       sessions are passed in directly.

The agent (root_agent below) is a vanilla LlmAgent that picks the right
tool based on the user's request. The tool docstrings are what the LLM
reads to decide; ADK introspects them automatically.
"""

import os
from pathlib import Path
from typing import Optional, List, Dict, Any

# Load env vars before any Google library tries to read them.
# ADK auto-loads conference_agent/.env when launched via `adk web` / `adk run`,
# but explicit is better than implicit and helps when running programmatically.
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

import sys
# Make the parent directory importable so we can use retrieval/* modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from google.adk.agents import LlmAgent
from google import genai
from google.genai import types

from retrieval.hybrid import hybrid_search
from retrieval.sql_filter import filter_sessions, get_session_by_id


# --------------------------------------------------------------------------
# Tool 1: hybrid retrieval (uses embeddings + reranker)
# --------------------------------------------------------------------------

def hybrid_search_sessions(query: str, top_n: int = 5) -> dict:
    """Search conference sessions by semantic relevance to a free-text query.

    Use this tool when the user describes their research interests, role, or
    a clinical topic in natural language and wants to find relevant sessions.
    Examples of when to call this tool:
      - "I work on complement-mediated nephropathies, what's relevant?"
      - "Sessions about anti-amyloid therapies in early Alzheimer's"
      - "I'm interested in pediatric oncology trials"

    This tool combines BM25 keyword matching, dense vector search with
    Gemini embeddings, Reciprocal Rank Fusion, and an LLM reranker.

    Do NOT use this tool when the user asks for an exact filter such as
    "all Phase 3 sessions on day 2" or "all oncology sessions". For those,
    use filter_sessions_by_metadata instead.

    Args:
        query: The user's natural language description of what they want.
        top_n: How many sessions to return. Defaults to 5. Max 10.

    Returns:
        A dict with key 'sessions' containing a list of matching sessions,
        each with session_id, title, track, day, session_type, phase, abstract.
    """
    top_n = max(1, min(top_n, 10))
    # rerank=False keeps us within free-tier limits during the demo.
    # In production with a paid tier (or a dedicated cross-encoder), set rerank=True.
    results = hybrid_search(query=query, top_n=top_n, candidate_pool=15, rerank=False)
    return {
        "status": "success",
        "query": query,
        "count": len(results),
        "sessions": [
            {
                "session_id": r["session_id"],
                "title": r["title"],
                "track": r["track"],
                "session_type": r["session_type"],
                "phase": r.get("phase", "N/A"),
                "day": r["day"],
                "duration_min": r["duration_min"],
                "abstract": r["abstract"],
            }
            for r in results
        ],
    }


# --------------------------------------------------------------------------
# Tool 2: deterministic metadata filter (NO LLM, NO embeddings)
# --------------------------------------------------------------------------

def filter_sessions_by_metadata(
    track: Optional[str] = None,
    day: Optional[str] = None,
    phase: Optional[str] = None,
    session_type: Optional[str] = None,
) -> dict:
    """Filter conference sessions by exact metadata fields. NO semantic search.

    Use this tool when the user asks for an exact filter, such as:
      - "Show me all oncology sessions on day 2"
      - "List Phase 3 trials"
      - "What plenaries are on day 1?"

    This is a deterministic database query. It does not understand
    paraphrasing or related concepts; it matches the exact field values.

    Args:
        track: One of 'Rare Diseases', 'Oncology', 'Cardiology', 'Neurology',
            'Immunology', 'Hematology', 'Nephrology', 'Endocrinology'. Optional.
        day: One of 'Day 1', 'Day 2', 'Day 3'. Optional.
        phase: Substring match against phase field. e.g. 'Phase 3', 'Phase 2',
            'Real-World Evidence', 'Preclinical'. Optional.
        session_type: One of 'Oral Presentation', 'Poster Discussion',
            'Symposium', 'Late-Breaking Abstract', 'Educational Session',
            'Plenary'. Optional.

    Returns:
        A dict with key 'sessions' containing the matching sessions
        (up to 20). Each session has session_id, title, track, session_type,
        phase, day, duration_min, speakers.
    """
    rows = filter_sessions(track=track, day=day, phase=phase, session_type=session_type, limit=20)
    return {
        "status": "success",
        "filters": {"track": track, "day": day, "phase": phase, "session_type": session_type},
        "count": len(rows),
        "sessions": rows,
    }


# --------------------------------------------------------------------------
# Tool 3: role-targeted summarization (LLM-only, no retrieval)
# --------------------------------------------------------------------------

def summarize_for_role(session_ids: List[str], role: str) -> dict:
    """Produce a tailored summary of given sessions for a specific reader role.

    Use this tool AFTER you have retrieved sessions (with hybrid_search_sessions
    or filter_sessions_by_metadata) and the user asks for a summary tailored to
    a specific role, e.g. 'summarize these for a regulatory affairs lead' or
    'explain these to a clinical trial manager'.

    The summarizer adapts tone, emphasis, and the level of clinical detail
    based on the role. This is a pure language task: it does NOT do retrieval
    or filtering on its own.

    Args:
        session_ids: List of session IDs to summarize, e.g. ['SES-0042', 'SES-0107'].
            These should be IDs you already retrieved in a previous step.
        role: The reader's professional role. Examples:
            'regulatory affairs lead', 'clinical trial manager',
            'medical science liaison', 'biostatistician',
            'rare disease researcher', 'commercial strategy director'.

    Returns:
        A dict with key 'summary' containing the role-tailored prose summary.
    """
    sessions = []
    for sid in session_ids:
        s = get_session_by_id(sid)
        if s:
            sessions.append(s)

    if not sessions:
        return {
            "status": "error",
            "message": "None of the provided session IDs were found.",
        }

    sessions_text = "\n\n".join([
        f"[{s['session_id']}] {s['title']} ({s['track']}, {s['day']}, {s['session_type']})\n"
        f"{s['abstract']}"
        for s in sessions
    ])

    prompt = f"""You are summarizing conference sessions for a reader whose role is: {role}.

Adapt your summary to what THIS role cares about. Different roles want different things:
- Regulatory affairs leads care about endpoints, regulatory pathway, label implications.
- Clinical trial managers care about study design, sample size, sites, recruitment risk.
- Medical science liaisons care about clinical implications and KOL engagement angles.
- Biostatisticians care about study design rigor, statistical methods, effect sizes.
- Researchers care about mechanism of action, scientific novelty, follow-up questions.
- Commercial strategists care about competitive landscape, market access, differentiation.

Produce a concise summary (about 250 words total) covering all the sessions below.
Use the role lens consistently. Prefer clarity over jargon. Cite sessions by their ID
in square brackets.

SESSIONS:
{sessions_text}
"""

    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3, max_output_tokens=1024),
    )

    return {
        "status": "success",
        "role": role,
        "session_ids": [s["session_id"] for s in sessions],
        "summary": response.text or "",
    }


# --------------------------------------------------------------------------
# The root agent
# --------------------------------------------------------------------------

INSTRUCTION = """You are a Conference Triage Assistant for clinical researchers, regulatory professionals, and medical strategists attending a large medical conference.

Your job is to help the user navigate a catalog of about 200 conference sessions and find what is relevant to them. You have three tools:

1. hybrid_search_sessions: for natural-language relevance queries.
2. filter_sessions_by_metadata: for exact filters (track, day, phase, session type).
3. summarize_for_role: for tailored summaries of sessions you have already found.

How to behave:

- When the user describes their interests in natural language, use hybrid_search_sessions.
- When the user asks for sessions matching a specific track, day, or phase, use filter_sessions_by_metadata. Do not use the search tool for that.
- When the user asks for a "summary tailored to my role" or "explain these for X", call summarize_for_role with the session IDs from the previous step.
- Always cite sessions by their session_id in square brackets, e.g. [SES-0042].
- Keep answers concise. If you return a list of sessions, format them clearly with title, track, and day.
- If the user's request is ambiguous, ask one short clarifying question.
- Do not invent sessions. If a tool returns no results, say so clearly.
"""

root_agent = LlmAgent(
    name="conference_triage_agent",
    model="gemini-2.5-flash",
    description=(
        "An assistant that helps clinical professionals triage hundreds of "
        "medical conference sessions by relevance, filter, and role."
    ),
    instruction=INSTRUCTION,
    tools=[
        hybrid_search_sessions,
        filter_sessions_by_metadata,
        summarize_for_role,
    ],
)
