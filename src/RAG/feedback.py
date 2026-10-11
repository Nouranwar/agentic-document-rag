import hashlib
import json
import time
from pathlib import Path

import numpy as np


def chunk_key(text: str) -> str:
    """Stable id for a chunk (same text -> same key across runs)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


class FeedbackStore:
    """Saves user feedback to a JSONL file and turns it into retrieval adjustments."""

    def __init__(self, path: str = "feedback.jsonl"):
        self.path = Path(path)
        self.records: list[dict] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                self.records = [json.loads(line) for line in f if line.strip()]

    def add(
        self,
        interaction_id: str,
        question: str,
        question_vec: np.ndarray,
        answer: str | None,
        chunk_keys: list[str],
        satisfied: bool,
        comment: str | None = None,
    ) -> dict:
        record = {
            "interaction_id": interaction_id,
            "timestamp": time.time(),
            "question": question,
            "question_vec": [round(float(x), 5) for x in question_vec],
            "answer": answer,
            "chunk_keys": chunk_keys,
            "rating": 1 if satisfied else -1,
            "comment": comment,
        }
        self.records.append(record)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def adjustments(self, query_vec: np.ndarray, threshold: float = 0.85) -> dict[str, float]:
        """Score change per chunk, learned only from feedback on SIMILAR past questions."""
        adj: dict[str, float] = {}
        for r in self.records:
            sim = float(np.dot(query_vec, np.array(r["question_vec"])))
            if sim >= threshold:
                for key in r["chunk_keys"]:
                    adj[key] = adj.get(key, 0.0) + r["rating"] * sim
        return adj

    def stats(self) -> dict:
        total = len(self.records)
        good = sum(1 for r in self.records if r["rating"] > 0)
        return {"total": total, "satisfied": good, "rate": (good / total) if total else None}