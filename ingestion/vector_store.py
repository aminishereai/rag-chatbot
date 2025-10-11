from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_huggingface import HuggingFaceEmbeddings
import faiss
from uuid import uuid4


class VectorStore:
    def __init__(self , save_path="..\data\faiss_index"):
        self.embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        index = faiss.IndexFlatL2((len(self.embedding_model.embed_query('Hello World'))))
        self.save_path = save_path
        self.vectorstore = FAISS(
            embedding_function= self.embedding_model,
            index = index,
            docstore =  InMemoryDocstore(),
            index_to_docstore_id={}
        )

    def save (self):
        self.vectorstore.save_local(self.save_path)

    def load(self):
        self.vectorstore.load_local(self.save_path,self.embedding_model ,allow_dangerous_deserialization = True)


    def add_embeddings(self , text_embeddings , chunks):
        metadatas = [chunk.metadata for chunk in chunks]
        uuid = [f'{uuid4()}{x}' for x in range(len(chunks))]

        self.vectorstore.afrom_embeddings(
            text_embeddings , 
            embedding= self.embedding_model,
            metadatas= metadatas,
            ids = uuid,

        )
        print("(DEBUG) text embeddings loaded succesfully")
    

    def add_chunks(self , chunks):
        metadatas = [chunk.metadata for chunk in chunks]
        uuid = [f'{uuid4()}{x}' for x in range(len(chunks))]
        contents= [chunk.page_content for chunk in chunks]

        self.vectorstore.afrom_texts(
            contents, 
            embedding= self.embedding_model,
            metadatas= metadatas,
            ids = uuid,
            

        )
        print("(DEBUG) chunks loaded succesfully")

