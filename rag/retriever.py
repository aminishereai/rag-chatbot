


def retrieve_chunks_and_make_prompt(query, vector_store, k=5):
    results = 	vector_store.vectorstore.similarity_search(query, k=k)
    sources = [doc.metadata.get('source', 'unknown') for doc in results]
    context = ''.join(f'\n\n--- source {i} ---\n\n' + doc.page_content for i, doc in enumerate(results))
    prompt = f"""System : You have to give response based on the given context and the query. Also Include the source at the end of query in small texts
                context : {context} 
                query : {query}
                sources: {''.join(f'{i}--{x}' for i , x in enumerate(sources))}"""
    return prompt 
    

