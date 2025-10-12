"""
Validation script for the RAG Chatbot.
- Ingests sample data
- Runs a few queries
- Shows retrieved chunks (with metadata)
- Generates answers using HuggingFace
"""

import os
from ingestion.loader import data_loader
from ingestion.splitter import chunk_documents
from ingestion.vector_store import VectorStore
from rag.retriever import retrieve_chunks_and_make_prompt
from rag.generator import generate_answer
from transformers import pipeline


PERSIST_DIR = os.path.join("data", "faiss_index")


def run_test():
    print("🔄 Starting RAG pipeline test...")

    # Step 1: Ingest documents
    docs = data_loader("data")
    chunks = chunk_documents(docs)
    vector_store = VectorStore(PERSIST_DIR)
    vector_store.load()
    vector_store.add_chunks(chunks)
    vector_store.save()
    print(f"✅ Ingestion complete: {len(chunks)} chunks added")

    # Step 2: Load generator model once
    generator_pipeline = pipeline("text2text-generation", model="google/flan-t5-base")

    # Step 3: Run sample queries
    sample_queries = [
        "What is FAISS used for?",
        "Who developed FAISS?",
        "Explain similarity search in FAISS."
    ]

    for q in sample_queries:
        print("\n" + "="*60)
        print(f"❓ Query: {q}")

        # Build prompt with improved retriever
        prompt, sources = retrieve_chunks_and_make_prompt(q, vector_store, k=3)

        # Show retrieved sources
        print("\n📂 Retrieved Sources:")
        for s in sources:
            print(f"  - {s}")

        # Generate answer
        answer = generate_answer(prompt, generator_pipeline, max_tokens=150)

        print("\n💡 Generated Answer:")
        print(answer)

    print("\n🎉 Test completed successfully!")


if __name__ == "__main__":
    run_test()
