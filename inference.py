import os
import sys
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.database.connection import Database
from src.database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.llm.llm_factory import LLMFactory
from src.RAG.RAGpipline import RAGPipeline

EMBEDDING_MODEL_SIZE = 1024

db = Database(dsn='postgresql://postgres:postgres@localhost:5434/rag_db')

with db:
    llm = LLMFactory.create('qwen')
    factory = VectorDBProviderFactory(embedding_size=EMBEDDING_MODEL_SIZE, db_client=db)
    vector_db = factory.create()
    vector_db.connect()

    rag = RAGPipeline(llm=llm, vector_db=vector_db)

    print("Chatbot ready")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break

        response = rag.ask(question)

        print("\nBot:\n", response["answer"])

        print("\n--- Retrieved docs ---")
        for i, doc in enumerate(response["retrieved"], start=1):
            print(f"\n[{i}] {doc}")

"""
"What are the main causes of plant diseases?" (Tests basic retrieval of the core subject.)

"How are bacterial pathogens transmitted to plants?" (Tests specific details about transmission and infection mechanisms.)

"Why is a uniform genetic background dangerous for crops?" (Tests the system's ability to find and explain vulnerabilities in agriculture, which was mentioned in the previous test.)

"What methods are used to control or prevent plant diseases?" (Tests retrieval from the "Control" section of the document.)

"Can you name some common types of plant diseases?" (Tests extracting lists or examples from the text.)

"What is the capital of France?" (Tests the system prompt constraints. Since it's an Agriculture assistant, it should refuse to answer or say the information isn't in the provided context.)
"""