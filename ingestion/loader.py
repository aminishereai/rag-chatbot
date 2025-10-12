import os
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader,
)

def data_loader(directory: str):
    """
    Loads documents from a directory and attaches metadata.
    Supports: PDF, TXT, DOCX, XLSX
    """
    documents = []
    directory = Path(directory)

    for file_path in directory.iterdir():
        if not file_path.is_file():
            continue

        try:
            if file_path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(file_path))
                loaded = loader.load()
                # Add metadata: source filename + page
                for i, doc in enumerate(loaded, 1):
                    doc.metadata.update({
                        "source": file_path.name,
                        "page": i,
                        "type": "pdf"
                    })
                documents.extend(loaded)

            elif file_path.suffix.lower() == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata.update({
                        "source": file_path.name,
                        "type": "text"
                    })
                documents.extend(loaded)

            elif file_path.suffix.lower() == ".docx":
                loader = Docx2txtLoader(str(file_path))
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata.update({
                        "source": file_path.name,
                        "type": "docx"
                    })
                documents.extend(loaded)

            elif file_path.suffix.lower() == ".xlsx":
                loader = UnstructuredExcelLoader(str(file_path))
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata.update({
                        "source": file_path.name,
                        "type": "excel"
                    })
                documents.extend(loaded)

        except Exception as e:
            print(f"⚠️ Error loading {file_path.name}: {e}")

    print(f"(DEBUG) Loaded {len(documents)} documents from {directory}")
    return documents
