import os
import sys
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.chat import ChatHistoryStore, ChatService
from src.configdb import settings
from src.database.connection import Database
from src.database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.llm.llm_factory import LLMFactory
from src.RAG.RAGpipline import RAGPipeline
from src.RAG.query_rewriter import QueryRewritingLLM

EMBEDDING_MODEL_SIZE = 1024

db = Database(dsn=settings.require_database_url())

with db:
    llm = LLMFactory.create('qwen')
    factory = VectorDBProviderFactory(embedding_size=EMBEDDING_MODEL_SIZE, db_client=db)
    vector_db = factory.create()
    vector_db.connect()

    rag = RAGPipeline(llm=llm, vector_db_provider=vector_db)

    chat = ChatService(
        rag=rag,
        history=ChatHistoryStore(db),
        rewriter=QueryRewritingLLM(llm, context_messages=3),
    )

    session_id = None
    print("Chatbot ready  (commands: /new = new session, /history = show transcript, "
          "/rewrite on|off = toggle query rewriting, exit = quit)")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break
        if question.lower() == "/new":
            session_id = None
            print("Started a new session.")
            continue
        if question.lower().startswith("/rewrite"):
            parts = question.split()
            if len(parts) == 2 and parts[1] in ("on", "off"):
                chat.rewriter.enabled = parts[1] == "on"
            print(f"Query rewriting is {'ON' if chat.rewriter.enabled else 'OFF'}")
            continue
        if question.lower() == "/history":
            if session_id is None:
                print("No active session yet.")
            else:
                for m in chat.get_history(session_id):
                    print(f"\n[{m['role']}] {m['content']}")
                    if m["rewritten_query"] and m["rewritten_query"] != m["content"]:
                        print(f"    (searched for: {m['rewritten_query']})")
            continue

        try:
            response = chat.chat(question, session_id=session_id)
        except Exception as e:
            print(f"Error while answering: {e}")
            continue

        session_id = response["session_id"]
        if response["rewritten_question"] != response["question"]:
            print(f"(rewritten query: {response['rewritten_question']})")

        print("\nBot:\n", response["answer"])

        print("\n--- Retrieved docs ---")
        for i, (text, score) in enumerate(response["retrieved"], start=1):
            snippet = " ".join(text.split())
            print(f"\n[{i}] score={score:.4f}  {snippet[:200]}")

"""
"What are the main causes of plant diseases?" (Tests basic retrieval of the core subject.)

"How are bacterial pathogens transmitted to plants?" (Tests specific details about transmission and infection mechanisms.)

"Why is a uniform genetic background dangerous for crops?" (Tests the system's ability to find and explain vulnerabilities in agriculture, which was mentioned in the previous test.)

"What methods are used to control or prevent plant diseases?" (Tests retrieval from the "Control" section of the document.)

"Can you name some common types of plant diseases?" (Tests extracting lists or examples from the text.)

"What is the capital of France?" (Tests the system prompt constraints. Since it's an Agriculture assistant, it should refuse to answer or say the information isn't in the provided context.)
"""