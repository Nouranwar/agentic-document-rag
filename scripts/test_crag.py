import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.configdb import settings
from src.database.connection import Database
from src.database.vectordb.providers.PGVectorProvider import PGVectorProvider
from src.llm.llmProvider.Qwen import QwenProvider
from src.agents import build_crag_graph


def main():
    with Database(settings.database_url) as db:
        vector_db = PGVectorProvider(db)
        llm = QwenProvider()
        graph = build_crag_graph(vector_db, llm)

        # Quick check if database has ingested chunks
        with db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM information_schema.tables WHERE table_name = 'documents_collection'"
                )
                if not cur.fetchone():
                    print("\nWarning: Database is empty. No documents found.")
                    print("To ingest documents from docs/, run: python scripts/ingest_doc.py\n")

        print("=== CRAG Interactive Test ===")
        print("Enter your question (Ctrl+C to quit):\n")

        while True:
            try:
                question = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nBye!")
                break

            if not question:
                continue

            last_chunks = []
            final_state = {}

            # Stream graph events node-by-node
            for event in graph.stream({"query": question}):
                for node_name, node_output in event.items():
                    final_state.update(node_output)

                    if node_name == "plan_queries":
                        print(f"\n[1] Planned Queries ({len(node_output.get('sub_queries', []))}):")
                        for q in node_output.get("sub_queries", []):
                            print(f"    - {q}")

                    elif node_name == "retrieve":
                        chunks = node_output.get("chunks", [])
                        last_chunks = chunks
                        print(f"\n[2] Retrieved Chunks ({len(chunks)}):")
                        if not chunks:
                            print("    (No chunks found in database)")
                        for i, doc in enumerate(chunks, 1):
                            preview = doc.text.replace("\n", " ")[:150]
                            print(f"    [{i}] score: {doc.score:.3f} | \"{preview}...\"")

                    elif node_name == "grade_documents":
                        relevant = node_output.get("relevant", [])
                        print(f"\n[3] Document Grading:")
                        print(f"    {len(relevant)} of {len(last_chunks)} chunks approved as relevant.")

                    elif node_name == "transform_query":
                        rewritten = node_output.get("sub_queries", [""])[0]
                        rewrite_num = node_output.get("rewrites", 1)
                        print(f"\n[Rewrite #{rewrite_num}]")
                        print(f"    Rewritten query: \"{rewritten}\"")

            print("\n" + "="*50)
            print("Final Result:")
            print(f"Total Rewrites: {final_state.get('rewrites', 0)}")
            relevant_docs = final_state.get("relevant", [])
            print(f"Approved Relevant Chunks: {len(relevant_docs)}")
            for i, doc in enumerate(relevant_docs, 1):
                print(f"\n--- Approved Chunk [{i}] (score: {doc.score:.3f}) ---")
                print(doc.text)
            print("="*50 + "\n")


if __name__ == "__main__":
    main()
