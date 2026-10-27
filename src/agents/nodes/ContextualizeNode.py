from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from ..prompts import CONTEXTUALIZE_SYSTEM
from ..state import SupervisorState


class ContextualizeNode:
    """Rewrite follow-up questions into standalone questions."""

    name = "contextualize"

    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    def __call__(self, state: SupervisorState) -> dict:
        messages = state.get("messages", [])

        if len(messages) <= 1:
            return {"question": self._get_last_user_message(messages), "hops": 0}

        response = self._llm.invoke(
            [
                SystemMessage(content=CONTEXTUALIZE_SYSTEM),
                *messages[-10:],
            ]
        )
        return {"question": response.content.strip(), "hops": 0}

    @staticmethod
    def _get_last_user_message(messages) -> str:
        """Return the most recent user message content."""
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return message.content
        return ""
