"""
Deterministic metadata filter over the SQLite sessions table.

This module is the answer to the question "where would you NOT use an LLM?".
Filtering by track, day, phase, session type is a database query.
There's no semantic reasoning needed; doing it with an LLM would be
slower, more expensive, and less reliable.
"""

import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional

DB_PATH = Path(__file__).parent.parent / "data" / "sessions.db"


def filter_sessions(
    track: Optional[str] = None,
    day: Optional[str] = None,
    phase: Optional[str] = None,
    session_type: Optional[str] = None,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """
    Return sessions matching the given metadata filters.

    All filters are exact match (case-insensitive). Pass None to ignore a filter.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        clauses = []
        params: List[Any] = []
        if track:
            clauses.append("LOWER(track) = LOWER(?)")
            params.append(track)
        if day:
            clauses.append("LOWER(day) = LOWER(?)")
            params.append(day)
        if phase:
            clauses.append("LOWER(phase) LIKE LOWER(?)")
            params.append(f"%{phase}%")
        if session_type:
            clauses.append("LOWER(session_type) = LOWER(?)")
            params.append(session_type)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT session_id, title, track, session_type, phase, day, duration_min, speakers
            FROM sessions
            {where}
            ORDER BY day, session_id
            LIMIT ?
        """
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_session_by_id(session_id: str) -> Optional[Dict[str, Any]]:
    """Look up a single session by its ID. No LLM, no embeddings, just SQL."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_sessions_by_ids(session_ids: List[str]) -> List[Dict[str, Any]]:
    """Bulk lookup. Used after retrieval to fetch full records for the top hits."""
    if not session_ids:
        return []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        placeholders = ",".join("?" for _ in session_ids)
        rows = conn.execute(
            f"SELECT * FROM sessions WHERE session_id IN ({placeholders})",
            session_ids,
        ).fetchall()
        # Preserve the input order (which is ranked by relevance)
        by_id = {r["session_id"]: dict(r) for r in rows}
        return [by_id[sid] for sid in session_ids if sid in by_id]
    finally:
        conn.close()
