from langgraph.graph import START, END, START, StateGraph

from ..config import AgentSettings
from ..llm import LLMFactory
from ..nodes import (
    ContextualizeNode,
    DirectAnswerNode,
    SupervisorNode,
    SynthesizeNode,
)
from ..state import SupervisorState


class SupervisorGraphBuilder:
    """Builds the Supervisor StateGraph."""

    ROUTES = {
        "retrieval": "retrieval",
        "documents": "documents",
        "direct": "direct_answer",
        "finish": "synthesize",
    }

    def __init__(self, retrieval_graph, document_graph, settings: AgentSettings):
        self._retrieval_graph = retrieval_graph
        self._document_graph = document_graph
        self._settings = settings

    def build(self, checkpointer=None):

        llm_factory = LLMFactory(self._settings)
        fast_llm = llm_factory.create("fast")
        generator_llm = llm_factory.create("generator")

        contextualize = ContextualizeNode(fast_llm)
        supervisor = SupervisorNode(fast_llm, self._settings)
        direct_answer = DirectAnswerNode(generator_llm)
        synthesize = SynthesizeNode(generator_llm)

        graph = StateGraph(SupervisorState)

        graph.add_node(contextualize.name, contextualize)
        graph.add_node(supervisor.name, supervisor)
        graph.add_node(direct_answer.name, direct_answer)
        graph.add_node(synthesize.name, synthesize)
        graph.add_node(
            "retrieval",
            self._wrap_subgraph_as_node(self._retrieval_graph, "retrieval"),
        )
        graph.add_node(
            "documents",
            self._wrap_subgraph_as_node(self._document_graph, "documents"),
        )

        graph.add_edge(START, contextualize.name)
        graph.add_edge(contextualize.name, supervisor.name)

        graph.add_conditional_edges(
            supervisor.name,
            self._get_next_route,
            self.ROUTES,
        )

        graph.add_edge("retrieval", supervisor.name)
        graph.add_edge("documents", supervisor.name)
        graph.add_edge(direct_answer.name, supervisor.name)
        graph.add_edge(synthesize.name, END)

        return graph.compile(checkpointer=checkpointer)

    @staticmethod
    def _get_next_route(state: SupervisorState) -> str:
        """Return the routing decision chosen by the supervisor."""
        return state["next"]

    def _wrap_subgraph_as_node(self, subgraph, agent_name: str):
        """Adapt a sub-graph into a supervisor node that returns an AgentResult."""

        def _subgraph_node(state: SupervisorState) -> dict:
            try:
                subgraph_output = subgraph.invoke(
                    {
                        "task": state.get("task", ""),
                        "question": state.get("question", ""),
                    }
                )
                agent_result = {
                    "agent": agent_name,
                    "task": state.get("task", ""),
                    "answer": subgraph_output.get("answer", ""),
                    "citations": subgraph_output.get("citations", []),
                    "status": subgraph_output.get("status", "ok"),
                }
            except Exception as exc:
                agent_result = {
                    "agent": agent_name,
                    "task": state.get("task", ""),
                    "answer": f"Agent failed: {exc}",
                    "citations": [],
                    "status": "error",
                }
            return {
                "agent_results": [agent_result],
                "hops": state.get("hops", 0) + 1,
            }

        return _subgraph_node
