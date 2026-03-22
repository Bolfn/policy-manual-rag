import argparse
from typing import Any, cast

import chromadb
from sentence_transformers import SentenceTransformer


DB_PATH = "data/chroma_db"
COLLECTION_NAME = "policy_manual"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3
MAX_CONTEXT_DISTANCE = 1.15
RETRIEVAL_MODEL = SentenceTransformer(MODEL_NAME)


def retrieve_chunks(query: str, top_k: int = TOP_K) -> dict[str, Any]:
    query_embedding = RETRIEVAL_MODEL.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    return cast(
        dict[str, Any],
        collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        ),
    )


def format_results(results: dict[str, Any], max_distance: float | None = None) -> list[dict[str, Any]]:
    formatted_results = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        if max_distance is not None and distance > max_distance:
            continue

        formatted_results.append(
            {
                "text": document,
                "metadata": metadata,
                "distance": distance,
            }
        )

    return formatted_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Question to search for in the indexed document.")
    args = parser.parse_args()

    results = format_results(retrieve_chunks(args.query), max_distance=None)

    for index, result in enumerate(results, start=1):
        print(f"Result {index}")
        print(f"Distance: {result['distance']}")
        print(f"Section: {result['metadata']['section_title']}")
        print(f"Pages: {result['metadata']['page_numbers']}")
        print(result["text"])
        print()
