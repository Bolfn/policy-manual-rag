# Policy Manual RAG

This project builds a fully local retrieval-augmented generation pipeline over a policy and procedures handbook PDF.

## Stack

- PDF extraction: `PyMuPDF`
- Text cleaning: `re`
- Chunk tokenization: `tiktoken`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector database: `Chroma`
- Answer generation: `google/flan-t5-base`
- Web UI: `Streamlit`

## Project Structure

- `src/extract.py`: extracts raw text from the PDF page by page
- `src/clean.py`: removes PDF noise and normalizes extracted text
- `src/split.py`: builds logical sections from the cleaned document using the table of contents
- `src/chunk.py`: creates token-based chunks from sections
- `src/embed.py`: generates normalized embeddings for all chunks
- `src/index.py`: builds and persists the local Chroma vector database
- `src/retrieve.py`: retrieves the top matching chunks for a query
- `src/chat.py`: terminal-based RAG chat
- `src/app.py`: Streamlit-based web UI
- `src/pipeline.py`: runs the preprocessing and indexing pipeline end to end
- `data/`: generated intermediate files and the local Chroma database
- `requirements.txt`: Python dependencies

## Models

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Generation model: `google/flan-t5-base`

## Generated Artifacts

The pipeline writes the following files into `data/`:

- `extracted_pages.json`
- `cleaned_pages.json`
- `sections.json`
- `chunked_documents.json`
- `embedded_chunks.json`
- `chroma_db/`

## Setup

```text
python -m venv .venv
```

Activate the virtual environment:

```text
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows cmd
.venv\Scripts\activate.bat
```

Then install the dependencies:

```text
pip install -r requirements.txt
```

## Input Document

The current pipeline is built around:

- `sample_policy_and_procedures_manual.pdf`

## Run The Pipeline

To rebuild the local data and vector index from scratch:

```text
python src/pipeline.py
```

This runs the full preprocessing flow in order:

1. PDF extraction
2. Text cleaning
3. Section splitting
4. Chunking
5. Embedding generation
6. Chroma index creation

If needed, the individual scripts in `src/` can still be run separately.

## Retrieval CLI

To inspect the top matching chunks for a query:

```text
python src/retrieve.py "What is the policy on direct deposit?"
```

## Terminal Chat

To run the terminal-based RAG chat:

```text
python src/chat.py
```

Type `exit` or `quit` to stop the loop.

## Streamlit App

To run the local web UI:

```text
streamlit run src/app.py
```

This opens the application in the browser on localhost.

## Usage Notes

- The preprocessing pipeline and the two user interfaces share the same generated `data/` artifacts.
- After the pipeline has been built, the user can choose either interface:
  - `python src/chat.py` for the CLI
  - `streamlit run src/app.py` for the web UI
