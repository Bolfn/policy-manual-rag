import json
from pathlib import Path

import chromadb


INPUT_PATH = Path("data/embedded_chunks.json")
DB_PATH = Path("data/chroma_db")
COLLECTION_NAME = "policy_manual"


def build_collection(chunks: list[dict]) -> None:
    client = chromadb.PersistentClient(path=str(DB_PATH))

    try:
        # Rebuild the collection from scratch so the local index stays in sync with the latest chunks.
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)

    collection.add(
        ids=[chunk["chunk_id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=[chunk["embedding"] for chunk in chunks],
        metadatas=[
            {
                "section_id": chunk["section_id"],
                "section_title": chunk["section_title"],
                "section_chunk_index": chunk["section_chunk_index"],
                "token_count": chunk["token_count"],
                "start_page": chunk["start_page"],
                "end_page": chunk["end_page"],
                "page_numbers": ",".join(str(page) for page in chunk["page_numbers"]),
                "embedding_model": chunk["embedding_model"],
            }
            for chunk in chunks
        ],
    )


def run_index() -> list[dict]:
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        embedded_chunks = json.load(f)

    build_collection(embedded_chunks)

    return embedded_chunks


if __name__ == "__main__":
    run_index()
