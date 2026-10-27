from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from ..prompts import DIRECT_ANSWER_SYSTEM
from ..state import AgentResult, SupervisorState


class DirectAnswerNode:
    """Handle greetings and out-of-scope questions."""

    name = "direct_answer"

    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    def __call__(self, state: SupervisorState) -> dict:
        response = self._llm.invoke(
            [
                SystemMessage(content=DIRECT_ANSWER_SYSTEM),
                {"role": "user", "content": state.get("question", "")},
            ]
        )
        return {"agent_results": [self._build_agent_result(response.content, state)]}

    def _build_agent_result(self, answer: str, state: SupervisorState) -> AgentResult:
        """Wrap the LLM answer as an AgentResult."""
        return {
            "agent": "direct",
            "task": state.get("question", ""),
            "answer": answer.strip(),
            "citations": [],
            "status": "ok",
        }
