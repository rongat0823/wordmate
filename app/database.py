"""SQLite access for WordMate AI. Data is stored in the Docker named volume."""
import json
import sqlite3
from pathlib import Path

DB_PATH = Path('/data/vocabulary.db')


def connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS vocabulary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            word TEXT NOT NULL,
            explanation TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )''')
        conn.execute('''CREATE UNIQUE INDEX IF NOT EXISTS idx_vocabulary_unique_word
                        ON vocabulary (LOWER(TRIM(word)))''')
        conn.execute('''CREATE TABLE IF NOT EXISTS ai_explanations (
            word TEXT PRIMARY KEY,
            version TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )''')
        conn.execute('''CREATE TABLE IF NOT EXISTS quiz_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            word_id INTEGER NOT NULL,
            correct INTEGER NOT NULL,
            answered_at TEXT DEFAULT CURRENT_TIMESTAMP
        )''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_quiz_answers_word ON quiz_answers (word_id, id)')


def save_word(word: str, explanation: str) -> int:
    with connect() as conn:
        cursor = conn.execute(
            'INSERT INTO vocabulary (word, explanation) VALUES (?, ?)',
            (word.strip(), explanation)
        )
        return cursor.lastrowid


def get_words() -> list[dict]:
    with connect() as conn:
        rows = conn.execute('''SELECT id, word, explanation, created_at
                               FROM vocabulary ORDER BY id DESC''').fetchall()
        return [dict(row) for row in rows]


def get_word_by_id(word_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute('''SELECT id, word, explanation, created_at
                              FROM vocabulary WHERE id = ?''', (word_id,)).fetchone()
        return dict(row) if row else None


def get_ai_explanations(version: str) -> dict[str, dict]:
    """All cached AI results of one version, keyed by case-folded word."""
    with connect() as conn:
        rows = conn.execute('SELECT word, content FROM ai_explanations WHERE version = ?', (version,))
        return {row['word']: json.loads(row['content']) for row in rows}


def get_ai_explanation(word: str, version: str) -> dict | None:
    with connect() as conn:
        row = conn.execute('SELECT content FROM ai_explanations WHERE word = ? AND version = ?',
                           (word.strip().casefold(), version)).fetchone()
        return json.loads(row['content']) if row else None


def save_ai_explanation(word: str, version: str, content: dict) -> None:
    with connect() as conn:
        conn.execute('INSERT OR REPLACE INTO ai_explanations (word, version, content) VALUES (?, ?, ?)',
                     (word.strip().casefold(), version, json.dumps(content, ensure_ascii=False)))


def save_quiz_answer(word_id: int, correct: bool) -> None:
    with connect() as conn:
        conn.execute('INSERT INTO quiz_answers (word_id, correct) VALUES (?, ?)', (word_id, int(correct)))


def get_recent_answers(limit: int) -> dict[int, list[bool]]:
    """The latest answers of every word, newest first."""
    with connect() as conn:
        rows = conn.execute('''SELECT word_id, correct FROM (
                                   SELECT id, word_id, correct,
                                          ROW_NUMBER() OVER (PARTITION BY word_id ORDER BY id DESC) AS position
                                   FROM quiz_answers)
                               WHERE position <= ? ORDER BY id DESC''', (limit,)).fetchall()
    recent = {}
    for row in rows:
        recent.setdefault(row['word_id'], []).append(bool(row['correct']))
    return recent


def delete_word(word_id: int) -> bool:
    with connect() as conn:
        conn.execute('DELETE FROM quiz_answers WHERE word_id = ?', (word_id,))
        cursor = conn.execute('DELETE FROM vocabulary WHERE id = ?', (word_id,))
        return cursor.rowcount > 0


def clear_test_words() -> int:
    """Developer-only Python helper: not exposed as an unauthenticated HTTP endpoint."""
    with connect() as conn:
        conn.execute('DELETE FROM quiz_answers')
        cursor = conn.execute('DELETE FROM vocabulary')
        return cursor.rowcount
