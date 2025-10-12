import os
from ingestion.loader import data_loader 
from ingestion.splitter import chunk_documents
from ingestion.vector_store import VectorStore
from rag.retriever import retrieve_chunks_and_make_prompt
from rag.generator import generate_answer
from transformers import pipeline

# Load generator model once globally
generator_pipeline = pipeline("text2text-generation", model="google/flan-t5-xl")

PERSIST_DIR = os.path.join("data", "faiss_index")


def ingestion(data_dir="data", persist=PERSIST_DIR):
    """Load documents, split into chunks, and update FAISS index."""
    docs = data_loader(data_dir)
    chunks = chunk_documents(docs)
    vectorstore = VectorStore(persist)
    if os.path.exists(persist):
        vectorstore.load()

    vectorstore.add_chunks(chunks)
    vectorstore.save()
    print(f"✅ Data ingestion completed successfully! {len(chunks)} chunks added.")
    return vectorstore  # return the in-memory store


def rag(query, vector_store, generator_pipeline, k=5, max_tokens=500):
    """Run a RAG query using an in-memory vector store."""
    prompt, sources = retrieve_chunks_and_make_prompt(query, vector_store, k=k)
    response = generate_answer(prompt, generator_pipeline, max_new_tokens=max_tokens)

    print("\n❓ Query:", query)
    print("📂 Sources:", "; ".join(sources))
    print("💡 Answer:", response)
    print("-" * 60)


def main():
    try:
        # Ingest once and keep vector store in memory
        vector_store = ingestion(persist=PERSIST_DIR)

        while True:
            query = input("\nHi, how may I help you? (type <quit> to exit): ")
            if query.strip().lower() == "<quit>":
                break
            rag(query, vector_store, generator_pipeline)

    except Exception as e:
        print(f"⚠️ Error generating response: {e}")


if __name__ == "__main__":
    main()
    print("Done ✅")
