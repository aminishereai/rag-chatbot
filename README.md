# RAG Chatbot

A local retrieval-augmented generation (RAG) chatbot that answers questions about your own documents and cites the file and page each answer came from. It runs entirely on your machine with open models: no API keys, no data leaves your laptop.

Built with **LangChain**, **FAISS**, **sentence-transformers** and **Hugging Face Transformers**.

## How it works

```
 data/*.pdf|txt|docx|xlsx
          │  ingestion/loader.py      load files, attach source + page metadata
          ▼
   chunks (1000 chars, 200 overlap)   ingestion/splitter.py
          │  ingestion/vector_store.py
          ▼
 all-MiniLM-L6-v2 embeddings ──► FAISS IndexFlatL2  (saved to data/faiss_index/)
                                        │
 question ──► embed ──► top-k chunks ───┘   rag/retriever.py
                              │
                              ▼
      grounded prompt: "answer ONLY from this context, cite sources"
                              │  rag/generator.py
                              ▼
               google/flan-t5 ──► answer + sources
```

- **Ingestion**: loads PDF, TXT, DOCX and XLSX files, keeping the filename and page number on every chunk so answers can be traced back.
- **Retrieval**: embeds the question with the same model and pulls the closest chunks from FAISS by L2 distance.
- **Generation**: builds a prompt that tells the model to answer only from the retrieved context and to say "I don't know" otherwise, then prints the answer with its sources.

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/aminishereai/rag-chatbot.git
cd rag-chatbot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py
```

The first run downloads the embedding model (~90 MB) and `flan-t5-base` (~1 GB) from Hugging Face. The repo ships with one sample document (`data/rag_and_faiss.txt`) so it works straight away. Drop your own PDFs, text, Word or Excel files into `data/` to chat with them instead. The index is rebuilt on each start, so it always matches what is in the folder.

Type `<quit>` to exit.

### Configuration

| Variable | Default | What it does |
|---|---|---|
| `RAG_MODEL` | `google/flan-t5-base` | Generator model. `google/flan-t5-large` gives better answers if you have the RAM. |
| `RAG_DATA_DIR` | `data` | Folder of documents to index. |

## Demo

<!-- demo GIF goes here: record `python main.py` answering a question about data/rag_and_faiss.txt -->

Each answer is printed with the documents it was drawn from:

```
❓ Query: What is FAISS used for?
📂 Sources: rag_and_faiss.txt, page N/A
💡 Answer: <generated answer, grounded in the retrieved chunks>
```

A scripted check that indexes `data/` and runs three sample questions:

```bash
python test.py
```

## Project structure

```
rag-chatbot/
├── ingestion/
│   ├── loader.py         # load PDF/TXT/DOCX/XLSX with source metadata
│   ├── splitter.py       # recursive character chunking
│   ├── embedder.py       # standalone sentence-transformers wrapper
│   └── vector_store.py   # FAISS wrapper: build, save, load, search
├── rag/
│   ├── retriever.py      # top-k retrieval + grounded prompt with citations
│   └── generator.py      # Hugging Face text2text generation
├── data/                 # your documents (sample included)
├── main.py               # interactive chat loop
└── test.py               # scripted end-to-end check
```

## Design choices

- **Fully local**: embeddings and generation run on CPU with open weights, so private documents never leave the machine.
- **Citations by construction**: source and page metadata are attached at load time and carried through to the prompt and the printed answer.
- **Exact search**: `IndexFlatL2` is exact and fast enough for personal document sets. Swapping in an IVF or HNSW index is a one-line change in `vector_store.py`.

## Roadmap

- Retrieval evaluation (hit rate / MRR on a labelled question set)
- Reranking retrieved chunks with a cross-encoder
- Incremental indexing instead of a rebuild on start
- Gradio web UI

## Author

Built by [Amin Giri](https://github.com/aminishereai).
