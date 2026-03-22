import json
from pathlib import Path

from sentence_transformers import SentenceTransformer


INPUT_PATH = Path("data/chunked_documents.json")
OUTPUT_PATH = Path("data/embedded_chunks.json")
MODEL_NAME = "all-MiniLM-L6-v2"


def embed_chunks(chunks: list[dict]) -> list[dict]:
    model = SentenceTransformer(MODEL_NAME)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True)

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunks.append(
            {
                **chunk,
                "embedding_model": MODEL_NAME,
                "embedding": embedding.tolist(),
            }
        )

    return embedded_chunks


def run_embed() -> list[dict]:
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        chunked_documents = json.load(f)

    embedded_chunks = embed_chunks(chunked_documents)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(embedded_chunks, f, ensure_ascii=False, indent=2)

    return embedded_chunks


if __name__ == "__main__":
    run_embed()
