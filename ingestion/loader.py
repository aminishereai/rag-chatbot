import os
from langchain_community.document_loaders import PyPDFLoader , TextLoader , Docx2txtLoader , UnstructuredExcelLoader
from pathlib import Path




def data_loader(directory):
    documents = []
    for file in os.listdir(directory):
        file_path = os.path.join(directory, file)
        if file.endswith(('.pdf')):
                try:
                    loader = PyPDFLoader(file_path)
                    loaded = loader.load()
                    documents.extend(loaded)
                except Exception as e:
                     print(f'Error loading file {e}')
                    

        elif file.endswith(('.txt')):
            try:
                loader  = TextLoader(file_path , encoding= 'utf-8' )
                loaded = loader.load()
                documents.extend(loaded)
            except Exception as e:
                     print(f'Error loading file {e}')

        elif file.endswith((".docx")):
            try:
                loader = Docx2txtLoader(file_path)
                loaded = loader.load()
                documents.extend(loaded)
            except Exception as e:
                     print(f'Error loading file {e}')

        
        elif file.endswith(('.xlsx')):
            try:
                loader = UnstructuredExcelLoader(file_path)
                loaded = loader.load()
                documents.extend(loaded)
            except Exception as e:
                     print(f'Error loading file {e}')

    return documents

