"""SQLite curiosity queue persistence."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class CuriosityStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        sql = Path(__file__).with_name("schema.sql").read_text()
        conn = sqlite3.connect(str(self.path))
        try:
            conn.executescript(sql)
            conn.commit()
        finally:
            conn.close()

    def insert_pending(
        self,
        *,
        question_text: str,
        belief_id: str,
        eig: float,
        status: str = "pending",
    ) -> str:
        qid = str(uuid.uuid4())
        conn = sqlite3.connect(str(self.path))
        try:
            conn.execute(
                """INSERT OR REPLACE INTO curiosity_questions (
                    question_id, question_text, related_belief_id,
                    expected_information_gain, generated_at, status
                ) VALUES (?,?,?,?,?,?)""",
                (qid, question_text, belief_id, float(eig), time.time(), status),
            )
            conn.commit()
        finally:
            conn.close()
        return qid

    def upsert_candidate(
        self,
        *,
        belief_id: str,
        question_text: str,
        eig: float,
    ) -> str:
        with self._lock:
            conn = sqlite3.connect(str(self.path))
            try:
                cur = conn.execute(
                    "SELECT question_id FROM curiosity_questions "
                    "WHERE related_belief_id = ? AND status = 'pending'",
                    (belief_id,),
                )
                row = cur.fetchone()
                gen_t = time.time()
                if row:
                    conn.execute(
                        "UPDATE curiosity_questions SET question_text = ?, "
                        "expected_information_gain = ?, generated_at = ? WHERE question_id = ?",
                        (question_text, float(eig), gen_t, row[0]),
                    )
                    conn.commit()
                    return str(row[0])
                qid = str(uuid.uuid4())
                conn.execute(
                    """INSERT INTO curiosity_questions (
                            question_id, question_text, related_belief_id,
                            expected_information_gain, generated_at, status)
                        VALUES (?,?,?,?,?,?)""",
                    (qid, question_text, belief_id, float(eig), gen_t, "pending"),
                )
                conn.commit()
                return qid
            finally:
                conn.close()

    def top_pending(self, *, k: int = 10) -> list[dict[str, Any]]:
        conn = sqlite3.connect(str(self.path))
        try:
            cur = conn.execute(
                "SELECT question_id, question_text, related_belief_id, "
                "expected_information_gain, generated_at, status FROM curiosity_questions "
                "WHERE status = 'pending' ORDER BY expected_information_gain DESC LIMIT ?",
                (int(k),),
            )
            rows = cur.fetchall()
        finally:
            conn.close()
        return [
            {
                "question_id": r[0],
                "question_text": r[1],
                "related_belief_id": r[2],
                "eig": r[3],
                "generated_at": r[4],
                "status": r[5],
            }
            for r in rows
        ]

    def mark_answered(self, question_id: str, answer_text: str) -> Mapping[str, Any] | None:
        ans = answer_text.strip()
        if not ans:
            return None
        conn = sqlite3.connect(str(self.path))
        try:
            cur = conn.execute(
                "SELECT * FROM curiosity_questions WHERE question_id = ? AND status IN ('pending','asked')",
                (question_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            now = time.time()
            conn.execute(
                """UPDATE curiosity_questions SET answer = ?, status = 'answered', answered_at = ?
                    WHERE question_id = ?""",
                (ans, now, question_id),
            )
            conn.commit()
        finally:
            conn.close()
        return {
            "question_id": row[0],
            "related_belief_id": row[2],
            "answer": ans,
        }
