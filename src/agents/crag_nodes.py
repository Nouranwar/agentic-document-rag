import re
from functools import partial
from langgraph.graph import END, START, StateGraph
from .retrieval_service import make_retrieval_tools
from .state import RetrievalState




def plan_queries(state: RetrievalState, llm):
    prompt = (
        f"Break down this question into 1 to 3 short search queries.\n"
        f"Return ONLY the queries, one per line. No intro, no bullet numbers.\n\n"
        f"Question: {state['query']}"
    )
    response = llm.generate_safe(prompt)
    queries = []
    if response and response.content:
        for line in response.content.splitlines():
            line = _clean_line(line)
            if line and not line.lower().startswith(("here are", "sure", "certainly")):
                queries.append(line)

    if not queries:
        queries = [state["query"]]

    return {"sub_queries": queries[:3], "rewrites": state.get("rewrites", 0)}

def _clean_line(text: str) -> str:
    cleaned = re.sub(r"^[\d\.\-\*\s\"\']+", "", text).strip(" \"'")
    return cleaned


def retrieve(state: RetrievalState, search_tool):
    queries = state["sub_queries"]
    results = search_tool.invoke({"queries": queries, "k": 5})
    return {"chunks": results}


def grade_documents(state: RetrievalState, llm):
    relevant = []
    question = state.get("query", "")
    for doc in state.get("chunks", []):
        prompt = (
            f"User Question: {question}\n\n"
            f"Document:\n{doc.text}\n\n"
            f"Is this document relevant to answering the question? Answer with only 'yes' or 'no'."
        )
        response = llm.generate_safe(prompt)
        if response and "yes" in response.content.strip().lower()[:10]:
            relevant.append(doc)
    return {"relevant": relevant}


def transform_query(state: RetrievalState, llm):
    prev_queries = ", ".join(f'"{q}"' for q in state.get("sub_queries", []))
    prompt = (
        f"Original Question: {state['query']}\n"
        f"Previous search queries that did not find relevant results: {prev_queries}\n\n"
        f"Rewrite this query using completely different keywords, synonyms, or broader concepts.\n"
        f"Return ONLY the rewritten query text. No explanations or intro."
    )
    response = llm.generate_safe(prompt)
    rewritten = ""
    for line in response.content.splitlines():
        line = _clean_line(line)


    if not rewritten:
        rewritten = state["query"]

    return {
        "sub_queries": [rewritten],
        "rewrites": state.get("rewrites", 0) + 1,
    }


def decide_after_grade(state: RetrievalState, max_rewrites: int) -> str:
    if state.get("relevant"):
        return "done"
    if state.get("rewrites", 0) < max_rewrites:
        return "rewrite"
    return "stop"


def build_crag_graph(vector_db, llm, reranker=None, max_rewrites: int = 2):
    search_single, search_multi = make_retrieval_tools(vector_db, llm, reranker=reranker)
    graph = StateGraph(RetrievalState)
    graph.add_node("plan_queries", partial(plan_queries, llm=llm))
    graph.add_node("retrieve", partial(retrieve, search_tool=search_multi))
    graph.add_node("grade_documents", partial(grade_documents, llm=llm))
    graph.add_node("transform_query", partial(transform_query, llm=llm))

    graph.add_edge(START, "plan_queries")
    graph.add_edge("plan_queries", "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges("grade_documents",partial(decide_after_grade, max_rewrites=max_rewrites),{"done": END, "rewrite": "transform_query", "stop": END} )
    graph.add_edge("transform_query", "retrieve")
    return graph.compile()
