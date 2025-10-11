from ingestion.loader import data_loader 
from ingestion.splitter import chunk_documents
from ingestion.embedder import EmbeddingManager
from ingestion.vector_store import VectorStore
import os
from rag.retriever import retrieve_chunks_and_make_prompt
from rag.generator import generate_answer

def ingestion(dir='data' , persist =r'data\faiss_index'):
    docs = data_loader(dir)
    chunks = chunk_documents(docs)
    vectorstore = VectorStore(persist)
    if os.path.exists(persist):
        vectorstore.load()

    vectorstore.add_chunks(chunks)
    vectorstore.save()
    print("Data Ingestion Completed Succesfully !!!")


    

def rag(query , k = 5 ,persist = r'data\faiss_index' , max_tokens = 100 , model_name = "google/flan-t5-base"):
    vector_store = VectorStore(persist)
    vector_store.load()
    prompt = retrieve_chunks_and_make_prompt(query , vector_store , k = k )
    response = generate_answer(prompt , model_name = model_name , max_new_tokens=max_tokens)
    print(response)

persist = os.path.join('data' , 'faiss_index')
def main():
    ingestion(persist = persist)

    while True:
        query = input("Hi how may i help you ? :") 
        if query == '<quit>':
            break   
        rag(query , persist = persist)
        

if __name__ == "__main__":
    main()
    print('Done')
