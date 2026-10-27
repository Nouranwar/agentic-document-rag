"""Public entry point for the agent system."""

from .config import AgentSettings
from .graphs.SupervisorGraphBuilder import SupervisorGraphBuilder
from langgraph.checkpoint.memory import MemorySaver


class AgentSystem:
    def __init__(self, graph, settings: AgentSettings):
        self._graph = graph
        self._settings = settings

    def ask(self, question: str, thread_id: str = "default") -> dict:
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self._settings.recursion_limit,
        }
        result = self._graph.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config,
        )
        return {
            "answer": result.get("final_answer", ""),
            "citations": result.get("citations", []),
        }


def build_agent_system(
    retrieval_graph,
    document_graph,
    settings: AgentSettings | None = None,
    checkpointer=None,
) -> AgentSystem:
    settings = settings or AgentSettings()

    if checkpointer is None:
        checkpointer = MemorySaver()

    graph = SupervisorGraphBuilder(retrieval_graph, document_graph, settings).build(
        checkpointer=checkpointer
    )

    return AgentSystem(graph, settings)
