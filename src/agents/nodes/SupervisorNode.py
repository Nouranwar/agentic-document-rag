from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from ..config import AgentSettings
from ..prompts import SUPERVISOR_SYSTEM
from ..schemas import RouteDecision
from ..state import SupervisorState


class SupervisorNode:
    """Route the question to the next agent."""

    name = "supervisor"

    def __init__(self, llm: BaseChatModel, settings: AgentSettings):
        self._llm = llm
        self._settings = settings

    def __call__(self, state: SupervisorState) -> dict:
        # Get the number of workflow steps completed so far.
        hops = state.get("hops", 0)

        if hops >= self._settings.max_hops:
            return {"next": "finish", "task": "summarize results"}

        structured_llm = self._llm.with_structured_output(RouteDecision)

        decision = structured_llm.invoke(
            [
                SystemMessage(content=SUPERVISOR_SYSTEM),
                self._build_supervisor_context(state),
            ]
        )

        # Return the selected next step and the task assigned to that agent.
        return {"next": decision.next, "task": decision.task}

    def _build_supervisor_context(self, state: SupervisorState) -> dict:

        results = state.get("agent_results", [])
        results_summary = (
            "\n".join(
                f"- {result['agent']}: {result['answer'][:200]}" for result in results
            )
            or "(none)"
        )

        return {
            "role": "user",
            "content": (
                f"Question: {state.get('question', '')}\n\n"
                f"Results so far:\n{results_summary}\n\n"
                f"Hops used: {state.get('hops', 0)}\n\n"
                "Status meanings:\n"
                "- ok: agent found an answer.\n"
                "- no_answer: agent found nothing relevant — try a different agent or finish.\n"
                "- error: agent failed — you may retry or finish honestly."
            ),
        }
