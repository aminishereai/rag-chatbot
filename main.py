"""Interactive RAG chatbot: index the files in data/, then answer questions with cited sources."""

import os

from transformers import pipeline

from ingestion.loader import data_loader
from ingestion.splitter import chunk_documents
from ingestion.vector_store import VectorStore
from rag.generator import generate_answer
from rag.retriever import retrieve_chunks_and_make_prompt

DATA_DIR = os.getenv("RAG_DATA_DIR", "data")
PERSIST_DIR = os.path.join(DATA_DIR, "faiss_index")
# flan-t5-base runs on a laptop CPU. Set RAG_MODEL=google/flan-t5-large (or -xl) for better answers.
GENERATOR_MODEL = os.getenv("RAG_MODEL", "google/flan-t5-base")


def ingestion(data_dir: str = DATA_DIR, persist: str = PERSIST_DIR) -> VectorStore:
    """Load documents, split them into chunks and build a fresh FAISS index.

    The index is rebuilt on every start so re-running never stores duplicate chunks.
    """
    docs = data_loader(data_dir)
    if not docs:
        raise SystemExit(f"No supported documents found in '{data_dir}/' (pdf, txt, docx, xlsx).")
    chunks = chunk_documents(docs)
    vector_store = VectorStore(persist)
    vector_store.add_chunks(chunks)
    vector_store.save()
    print(f"✅ Indexed {len(docs)} documents as {len(chunks)} chunks.")
    return vector_store


def rag(query: str, vector_store: VectorStore, generator, k: int = 4, max_new_tokens: int = 256) -> str:
    """Retrieve the top-k chunks for a query and generate a grounded answer."""
    prompt, sources = retrieve_chunks_and_make_prompt(query, vector_store, k=k)
    answer = generate_answer(prompt, generator, max_new_tokens=max_new_tokens)

    print("\n❓ Query:", query)
    print("📂 Sources:", "; ".join(dict.fromkeys(sources)))
    print("💡 Answer:", answer)
    print("-" * 60)
    return answer


def main() -> None:
    vector_store = ingestion()
    print(f"Loading generator model {GENERATOR_MODEL} ...")
    generator = pipeline("text2text-generation", model=GENERATOR_MODEL)

    while True:
        try:
            query = input("\nAsk a question about your documents (type <quit> to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() == "<quit>":
            break
        if query:
            rag(query, vector_store, generator)


if __name__ == "__main__":
    main()
