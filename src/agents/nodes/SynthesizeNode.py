from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from ..prompts import SYNTHESIZE_SYSTEM
from ..state import AgentResult, SupervisorState


class SynthesizeNode:
    """Merge agent results into the final answer."""

    name = "synthesize"

    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    def __call__(self, state: SupervisorState) -> dict:
        results = state.get("agent_results", [])
        usable_results = [r for r in results if r["status"] == "ok"]

        if not results:
            return {
                "final_answer": self._build_no_answer_message(results),
                "citations": [],
            }

        if len(results) == 1:
            return self._use_single_result(results[0])

        return self._merge_results(results, state.get("question", ""))

    @staticmethod
    def _build_no_answer_message(results: list[AgentResult]) -> str:
        """Build an honest message when no agent produced an answer."""
        if any(r["status"] == "error" for r in results):
            return (
                "Sorry, I could not answer your question because one or more "
                "agents failed. Please try again."
            )
        return (
            "Sorry, I could not find enough information to answer your question. "
            "Could you rephrase it or provide more details?"
        )

    def _use_single_result(self, result: AgentResult) -> dict:
        """Return the only result as-is, without an LLM call."""
        return {
            "final_answer": result["answer"],
            "citations": result.get("citations", []),
        }

    def _merge_results(self, results: list[AgentResult], question: str) -> dict:
        """Merge multiple results via one LLM call."""
        response = self._llm.invoke(
            [
                SystemMessage(content=SYNTHESIZE_SYSTEM),
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\n"
                        f"Results:\n{self._format_results_for_llm(results)}"
                    ),
                },
            ]
        )
        all_citations = [
            citation for result in results for citation in result.get("citations", [])
        ]
        return {
            "final_answer": response.content.strip(),
            "citations": all_citations,
        }

    @staticmethod
    def _format_results_for_llm(results: list[AgentResult]) -> str:
        """Format all agent results into a single readable block for the LLM."""
        return "\n\n".join(
            f"[{result['agent']}] {result['answer']}" for result in results
        )
