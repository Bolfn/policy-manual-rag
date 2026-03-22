import json
import re
from pathlib import Path


INPUT_PATH = Path("data/extracted_pages.json")
OUTPUT_PATH = Path("data/cleaned_pages.json")


def clean_page_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize common unicode punctuation to simpler ASCII variants.
    text = text.replace("’", "'")
    text = text.replace("“", '"')
    text = text.replace("”", '"')
    text = text.replace("‘", "'")

    # Remove recurring PDF header/footer noise.
    text = re.sub(r"^\s*Sample Policies and Procedures Manual v 2\.1\s*\n?", "", text)
    text = re.sub(r"^\s*Page \d+ of 67\s*\n?", "", text)

    # Normalize common bullet glyphs.
    text = text.replace("", "- ")

    # Fix word breaks caused by line-wrap hyphenation.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Turn single newlines inside paragraphs into spaces.
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Collapse excess whitespace while preserving paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_pages(pages: list[dict]) -> list[dict]:
    cleaned_pages = []

    for page in pages:
        cleaned_pages.append(
            {
                "page_number": page["page_number"],
                "text": clean_page_text(page["text"]),
            }
        )

    return cleaned_pages


def run_clean() -> list[dict]:
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        extracted_pages = json.load(f)

    cleaned_pages = clean_pages(extracted_pages)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(cleaned_pages, f, ensure_ascii=False, indent=2)

    return cleaned_pages


if __name__ == "__main__":
    run_clean()
