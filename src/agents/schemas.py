"""
Structured LLM outputs:

These Pydantic models define the expected structure of the data
returned by the LLM.
"""

from typing import Literal
from pydantic import BaseModel


class RouteDecision(BaseModel):
    next: Literal["retrieval", "documents", "direct", "finish"]
    task: str
    reasoning: str = ""


class QueryPlan(BaseModel):
    """Stores the list of sub-queries generated from the user's question."""

    sub_queries: list[str]


class DocGrades(BaseModel):
    """Stores the IDs of documents considered relevant to the query."""

    relevant_ids: list[int]


class Reflection(BaseModel):
    """Evaluates whether the generated answer is reliable and complete."""

    grounded: bool
    answers_question: bool
    missing: str = ""
