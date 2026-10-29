import os
from dotenv import load_dotenv
load_dotenv()

from src.configdb import settings
from src.database.connection import Database
from src.database.vectordb.providers.PGVectorProvider import PGVectorProvider
from src.llm.llmProvider.Qwen import QwenProvider
from src.agents import build_crag_graph, build_agent_system
from src.agents.config import AgentSettings


def main():
    db = Database(settings.database_url)
    db.open()
    vector_db = PGVectorProvider(db)
    llm = QwenProvider()

    crag = build_crag_graph(vector_db, llm)

    # Groq active fast model with full tool-calling support on your account:
    fast_model = os.getenv("FAST_MODEL", "openai/gpt-oss-20b")
    agent_settings = AgentSettings(_env_file=None, fast_model=fast_model)

    system = build_agent_system(
        retrieval_graph=crag,
        document_graph=None,
        settings=agent_settings,
    )

    print("Agent is ready. Type your question ('q' to quit):\n")
    turn = 0
    while True:
        question = input("You: ").strip()
        if not question or question.lower() == "q":
            break

        turn += 1
        result = system.ask(question, thread_id=f"turn_{turn}")
        print(f"\nAssistant:\n{result['answer']}\n")

        citations = result.get("citations", [])
        if citations:
            seen_texts = set()
            unique_citations = []
            for c in citations:
                clean = " ".join(c["text"].split())
                if clean not in seen_texts:
                    seen_texts.add(clean)
                    unique_citations.append(c)

            print("--- References / Sources ---")
            for i, c in enumerate(unique_citations, 1):
                source = f" (file: {c['filename']})" if c.get("filename") else ""
                clean_snippet = " ".join(c["text"].split())[:200]
                print(f"[{i}] {clean_snippet}...{source}")
            print()


if __name__ == "__main__":
    main()
