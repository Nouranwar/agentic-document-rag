from functools import partial
from langgraph.graph import END

def _text(response) -> str:
    return (response.content or "").strip() if response else ""

def _yes(response) -> bool:
    return _text(response).lower().startswith("yes")

def generate(state, llm):
    context = "\n\n".join(
        f"[{i + 1}] {doc.text}" for i, doc in enumerate(state.get("relevant", []))
    )
    feedback = state.get("feedback", "")
    feedback_block = (
        f"\nYour previous answer had a problem: {feedback}\n"
        f"Fix it. Use ONLY the context.\n"
        if feedback
        else ""
    )
    prompt = (
        f"Answer the question using ONLY the context below. "
        f"If the context is not enough, say what is missing.\n"
        f"{feedback_block}\n"
        f"Context:\n{context}\n\n"
        f"Question: {state['query']}\n\nAnswer:"
    )
    answer = _text(llm.generate_safe(prompt))
    return {"answer": answer, "generations": state.get("generations", 0) + 1}

def reflect(state, llm):
    context = "\n\n".join(doc.text for doc in state.get("relevant", []))
    answer = state.get("answer", "")

    # 1) Groundedness: is every claim supported by the context?
    grounded_prompt = (
        f"Context:\n{context}\n\nAnswer:\n{answer}\n\n"
        f"Is every claim in the answer supported by the context? "
        f"Answer with only 'yes' or 'no'."
    )
    grounded = _yes(llm.generate_safe(grounded_prompt))

    # 2) Usefulness: does it actually answer the question?
    useful_prompt = (
        f"Question: {state['query']}\n\nAnswer:\n{answer}\n\n"
        f"Does the answer directly address the question? "
        f"Answer with only 'yes' or 'no'."
    )
    useful = _yes(llm.generate_safe(useful_prompt))

    feedback = ""
    if not grounded:
        feedback = "It contains claims that are not supported by the context."
    elif not useful:
        feedback = "It does not directly answer the question."

    return {"grounded": grounded, "useful": useful, "feedback": feedback}

def decide_after_reflect(state, max_generations: int, max_rewrites: int) -> str:
    if state.get("grounded") and state.get("useful"):
        return "done"
    if not state.get("grounded") and state.get("generations", 0) < max_generations:
        return "regenerate"          # hallucination -> regenerate from same docs
    if state.get("grounded") and state.get("rewrites", 0) < max_rewrites:
        return "rewrite"             # grounded but off-topic -> search again
    return "stop"


def no_answer(state):
    return {"answer": state.get("answer") or "I couldn't find enough relevant information to answer this."}

def add_self_rag(graph, llm, max_generations: int = 2, max_rewrites: int = 2):
    """Adds generate/reflect nodes. Returns the name of the entry node."""
    graph.add_node("generate", partial(generate, llm=llm))
    graph.add_node("reflect", partial(reflect, llm=llm))
    graph.add_node("no_answer", no_answer)

    graph.add_edge("generate", "reflect")
    graph.add_conditional_edges(
        "reflect",
        partial(decide_after_reflect, max_generations=max_generations, max_rewrites=max_rewrites),
        {
            "done": END,
            "regenerate": "generate",
            "rewrite": "transform_query",
            "stop": END,
        },
    )
    graph.add_edge("no_answer", END)
    return "generate"