"""Separate question inputs from source locations, reference labels and scoring metadata."""

import re
from collections import Counter
from typing import Literal

from pydantic import Field

from .models import Contract


class SourceQuestion(Contract):
    id: str
    split: Literal["development", "evaluation"]
    question: str = Field(min_length=20, max_length=2000)
    paper_ids: list[str] = Field(min_length=1, max_length=3)


COUNTS = {
    "development": {"numerical": 6, "semantic": 4, "hybrid": 3, "chart": 4, "unanswerable": 3},
    "evaluation": {"numerical": 12, "semantic": 8, "hybrid": 6, "chart": 8, "unanswerable": 6},
}


def validate_questions(questions, tasks, papers):
    typed = [SourceQuestion.model_validate(q) for q in questions]
    ids = {q.id for q in typed}
    if len(ids) != len(typed) or ids != set(tasks):
        raise ValueError("Question IDs must be unique and match the separate task registry")
    if len({re.sub(r"\s+", " ", q.question).lower() for q in typed}) != len(typed):
        raise ValueError("Repeated question text")
    seen = {split: set() for split in COUNTS}
    for split, expected in COUNTS.items():
        actual = Counter(tasks[q.id]["category"] for q in typed if q.split == split)
        if actual != Counter(expected):
            raise ValueError("Frozen question mix differs from the declared protocol")
    for q in typed:
        if len(set(q.paper_ids)) != len(q.paper_ids):
            raise ValueError("Repeated paper in a question")
        for pid in q.paper_ids:
            if pid not in papers or papers[pid]["split"] != q.split:
                raise ValueError("Question violates the pre-existing paper split")
            seen[q.split].add(pid)
    if seen["development"] & seen["evaluation"]:
        raise ValueError("Source paper leakage between splits")
    return typed


def model_input(question, papers):
    """Strict allowlist: IDs, split, task categories and scoring/source annotations never enter prompts."""
    q = SourceQuestion.model_validate(question)
    return {
        "question": q.question,
        "papers": [{"paper_id": pid, "title": papers[pid]["title"]} for pid in q.paper_ids],
    }
