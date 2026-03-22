import json
from pathlib import Path

import fitz


PDF_PATH = Path("sample_policy_and_procedures_manual.pdf")
OUTPUT_PATH = Path("data/extracted_pages.json")


def extract_text_by_page(pdf_path: Path) -> list[dict]:
    pages = []

    with fitz.open(pdf_path) as doc:
        for page_index in range(len(doc)):
            page = doc[page_index]
            text = page.get_text("text")
            pages.append(
                {
                    "page_number": page_index + 1,
                    "text": text,
                }
            )

    return pages


def run_extract() -> list[dict]:
    extracted_pages = extract_text_by_page(PDF_PATH)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(extracted_pages, f, ensure_ascii=False, indent=2)

    return extracted_pages


if __name__ == "__main__":
    run_extract()
