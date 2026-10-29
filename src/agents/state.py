from operator import add
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Citation(TypedDict):
    index: int
    text: str
    score: float
    filename: str | None
    chunk_id: str | None


class AgentResult(TypedDict):
    agent: Literal["retrieval", "documents", "direct", "web"]
    task: str
    answer: str
    citations: list[Citation]
    status: Literal["ok", "no_answer", "error"]


class SupervisorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    next: str
    task: str
    agent_results: Annotated[list[AgentResult], add]
    hops: int
    final_answer: str
    citations: list[Citation]


class RetrievalState(TypedDict, total=False):
    task: str
    query: str
    sub_queries: list[str]
    candidates: list[Citation]
    chunks: list[Citation]
    relevant: list[Citation]
    answer: str
    reflection: dict
    rewrites: int
    generations: int
    regenerations: int
    status: Literal["ok", "no_answer", "error"]
    citations: list[Citation]
    feedback: str
    grounded: bool
    useful: bool
