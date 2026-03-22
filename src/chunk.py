import json
from pathlib import Path

import tiktoken


INPUT_PATH = Path("data/sections.json")
OUTPUT_PATH = Path("data/chunked_documents.json")
ENCODING_NAME = "cl100k_base"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MIN_CHUNK_TOKENS = 100


def chunk_text(text: str, encoding: tiktoken.Encoding) -> list[dict]:
    tokens = encoding.encode(text)
    chunked_documents = []
    start = 0
    step = CHUNK_SIZE - CHUNK_OVERLAP

    while start < len(tokens):
        end = min(start + CHUNK_SIZE, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = encoding.decode(chunk_tokens).strip()

        if chunk_text:
            chunked_documents.append(
                {
                    "token_start": start,
                    "token_end": end,
                    "token_count": len(chunk_tokens),
                    "text": chunk_text,
                }
            )

        start += step

    if len(chunked_documents) >= 2 and chunked_documents[-1]["token_count"] < MIN_CHUNK_TOKENS:
        previous_chunk = chunked_documents[-2]
        last_chunk = chunked_documents[-1]
        combined_start = previous_chunk["token_start"]
        combined_end = last_chunk["token_end"]
        combined_tokens = tokens[combined_start:combined_end]
        midpoint = len(combined_tokens) // 2

        chunked_documents[-2:] = [
            {
                "token_start": combined_start,
                "token_end": combined_start + midpoint,
                "token_count": midpoint,
                "text": encoding.decode(combined_tokens[:midpoint]).strip(),
            },
            {
                "token_start": combined_start + midpoint,
                "token_end": combined_end,
                "token_count": len(combined_tokens) - midpoint,
                "text": encoding.decode(combined_tokens[midpoint:]).strip(),
            },
        ]

    return chunked_documents


def chunk_sections(sections: list[dict]) -> list[dict]:
    encoding = tiktoken.get_encoding(ENCODING_NAME)
    chunked_documents = []

    for section in sections:
        section_chunks = chunk_text(section["text"], encoding)

        for section_chunk_index, chunk in enumerate(section_chunks, start=1):
            chunked_documents.append(
                {
                    "chunk_id": f"chunk-{len(chunked_documents) + 1}",
                    "section_id": section["section_id"],
                    "section_title": section["title"],
                    "section_chunk_index": section_chunk_index,
                    "token_start": chunk["token_start"],
                    "token_end": chunk["token_end"],
                    "token_count": chunk["token_count"],
                    "start_page": section["start_page"],
                    "end_page": section["end_page"],
                    "page_numbers": section["page_numbers"],
                    "text": chunk["text"],
                }
            )

    return chunked_documents


def run_chunk() -> list[dict]:
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    chunked_documents = chunk_sections(payload["sections"])

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(chunked_documents, f, ensure_ascii=False, indent=2)

    return chunked_documents


if __name__ == "__main__":
    run_chunk()
