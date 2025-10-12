"""
Quick validation script for the RAG Chatbot.
This script ingests sample data, runs a few queries, and prints responses.
"""

from ingestion.loader import data_loader
from ingestion.splitter import chunk_documents
from ingestion.vector_store import VectorStore
from rag.retriever import retrieve_chunks_and_make_prompt
from rag.generator import generate_answer
from transformers import pipeline
import os

PERSIST_DIR = os.path.join("data", "faiss_index")

def run_test():
    print("🔄 Starting RAG pipeline test...")

    # Step 1: Ingest documents
    docs = data_loader("data")
    chunks = chunk_documents(docs)
    vector_store = VectorStore(PERSIST_DIR)
    if os.path.exists(PERSIST_DIR):
        vector_store.load()
    vector_store.add_chunks(chunks)
    vector_store.save()
    print("✅ Ingestion complete")

    # Step 2: Load generator model once
    generator_pipeline = pipeline("text2text-generation", model="google/flan-t5-xl")

    # Step 3: Run sample queries
    sample_queries = [
        "What is retrieval-augmented generation?",
        "What is FAISS used for?",
        "Explain embeddings in simple terms."
    ]

    for q in sample_queries:
        print(f"\n❓ Query: {q}")
        prompt = retrieve_chunks_and_make_prompt(q, vector_store, k=3)
        answer = generate_answer(prompt, generator_pipeline, max_tokens=150)
        print(f"💡 Answer: {answer}")

    print("\n🎉 Test completed successfully!")

if __name__ == "__main__":
    run_test()
