def retrieve_chunks_and_make_prompt(query, vector_store, k=5):
    # Retrieve top-k chunks
    results = vector_store.vectorstore.similarity_search(query, k=k)

    # Build context with clear separators and metadata
    context_sections = []
    sources = []
    for i, doc in enumerate(results, 1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        sources.append(f"{src}, page {page}")
        context_sections.append(
            f"--- Source {i}: {src}, page {page} ---\n{doc.page_content}"
        )

    context = "\n\n".join(context_sections)

    # Build the final prompt
    prompt = f"""
System: You are a helpful assistant. Answer the query using ONLY the provided context.
If the answer is not in the context, say you don't know.
Always include the sources you used at the end of your answer in parentheses.

Context:
{context}

Query:
{query}

Sources:
{'; '.join(sources)}
"""
    return prompt, sources
