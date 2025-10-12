import os
import faiss
from uuid import uuid4
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_huggingface import HuggingFaceEmbeddings


class VectorStore:
    def __init__(self, save_path=None):
        self.embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        dim = len(self.embedding_model.embed_query("Hello World"))
        index = faiss.IndexFlatL2(dim)
        self.save_path = save_path or os.path.join("data", "faiss_index")
        self.vectorstore = FAISS(
            embedding_function=self.embedding_model,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={}
        )

    def save(self):
        self.vectorstore.save_local(self.save_path)

    def load(self):
        if os.path.exists(self.save_path):
            self.vectorstore = FAISS.load_local(
                self.save_path,
                self.embedding_model,
                allow_dangerous_deserialization=True
            )
            print("(DEBUG) FAISS index loaded successfully")
        else:
            print("(DEBUG) No saved index found, starting fresh")

    def add_chunks(self, chunks):
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [f"{uuid4()}_{i}" for i in range(len(chunks))]
        contents = [chunk.page_content for chunk in chunks]

        self.vectorstore.add_texts(
            contents,
            metadatas=metadatas,
            ids=ids,
        )
        print(f"(DEBUG) {len(chunks)} chunks loaded successfully")

    def search(self, query, k=3):
        return self.vectorstore.similarity_search(query, k=k)
