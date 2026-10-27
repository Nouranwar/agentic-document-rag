from typing import TypedDict
from src.models import RetrievedDocument


class RetrievalState(TypedDict, total=False):
    query: str
    sub_queries: list[str]
    chunks: list[RetrievedDocument]
    relevant: list[RetrievedDocument]
    rewrites: int
    answer: str

