"""
Standalone demo runner for the Conference Triage Agent.

Useful when you want to show the agent's reasoning in a terminal
during the meeting, instead of clicking around the ADK Web UI.

Runs three pre-baked queries that exercise all three tools.
"""

import asyncio
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / "conference_agent" / ".env")

from google.genai import types
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

# Import the agent
sys.path.insert(0, str(Path(__file__).parent))
from conference_agent.agent import root_agent


APP_NAME = "conference_triage_demo"
USER_ID = "demo_user"


# Three queries that demonstrate the three tool patterns
DEMO_QUERIES = [
    {
        "title": "Query 1 — Semantic search via hybrid retrieval",
        "explanation": (
            "The user describes their research area in natural language. "
            "Expected tool: hybrid_search_sessions. "
            "This exercises BM25 + vector + RRF + LLM reranker."
        ),
        "query": (
            "I'm a clinical researcher focused on complement-mediated "
            "nephropathies and rare kidney diseases. Which sessions should I attend?"
        ),
    },
    {
        "title": "Query 2 — Deterministic metadata filter (no LLM in the body)",
        "explanation": (
            "Exact filter request. Expected tool: filter_sessions_by_metadata. "
            "This is the case where using AI would be the wrong choice."
        ),
        "query": "List all Phase 3 oncology sessions on Day 2.",
    },
    {
        "title": "Query 3 — Chained tools: search then summarize for a role",
        "explanation": (
            "The agent should call hybrid_search_sessions first, then chain into "
            "summarize_for_role with the IDs from the search."
        ),
        "query": (
            "Find the top 3 sessions on anti-PD-1 cancer immunotherapy "
            "and give me a summary for a regulatory affairs lead."
        ),
    },
]


async def run_one(runner: Runner, session_id: str, query_text: str):
    print(f">>> USER: {query_text}\n")
    content = types.Content(role="user", parts=[types.Part(text=query_text)])

    final_text = None
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        # Show tool calls so the demo audience can see decomposition happening
        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "function_call", None):
                    fc = part.function_call
                    print(f"   [tool call] {fc.name}({dict(fc.args) if fc.args else {}})")
                elif getattr(part, "function_response", None):
                    fr = part.function_response
                    # Just show that the tool returned, not the full payload
                    resp = fr.response or {}
                    n = resp.get("count") if isinstance(resp, dict) else None
                    if n is not None:
                        print(f"   [tool result] {fr.name} returned {n} items")
                    else:
                        print(f"   [tool result] {fr.name} ok")

        if event.is_final_response() and event.content and event.content.parts:
            final_text = event.content.parts[0].text

    print(f"\n<<< AGENT:\n{final_text}\n")
    print("=" * 80)


async def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("ERROR: GOOGLE_API_KEY not set in conference_agent/.env")
        sys.exit(1)

    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID
    )
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    for i, q in enumerate(DEMO_QUERIES, 1):
            print("\n" + "=" * 80)
            print(f"{q['title']}")
            print("-" * 80)
            print(f"Why this query: {q['explanation']}\n")
            await run_one(runner, session.id, q["query"])
            # Free tier limit: gemini-2.5-flash is 5 req/min. Each demo query
            # spawns 2-4 internal calls (agent reasoning + reranker + summarizer).
            # Sleep between queries to stay safely below the limit.
            if i < len(DEMO_QUERIES):
                print("\n[waiting 30s to respect free-tier rate limit...]\n")
                await asyncio.sleep(30)

if __name__ == "__main__":
    asyncio.run(main())
