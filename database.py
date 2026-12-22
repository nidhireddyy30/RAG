
import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chat_history.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def init_db():
    with get_connection() as conn:
        conn.execute("PRAGMA journal_mode=WAL")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_query TEXT NOT NULL,
                bot_answer TEXT NOT NULL,
                citations_json TEXT,
                is_out_of_scope INTEGER DEFAULT 0,
                timestamp TEXT NOT NULL
            )
        """)


def save_chat(
    session_id: str,
    query: str,
    answer: str,
    citations: list,
    out_of_scope: bool = False
):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO chat_logs (
                session_id,
                user_query,
                bot_answer,
                citations_json,
                is_out_of_scope,
                timestamp
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            query,
            answer,
            json.dumps(citations),
            int(out_of_scope),
            datetime.now(timezone.utc).isoformat()
        ))


def get_history(session_id: str):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT
                user_query,
                bot_answer,
                citations_json,
                timestamp
            FROM chat_logs
            WHERE session_id = ?
            ORDER BY id ASC
        """, (session_id,)).fetchall()

    history = []

    for row in rows:
        try:
            citations = json.loads(row["citations_json"] or "[]")
        except (json.JSONDecodeError, TypeError):
            citations = []

        history.append({
            "query": row["user_query"],
            "answer": row["bot_answer"],
            "citations": citations,
            "timestamp": row["timestamp"]
        })

    return history
