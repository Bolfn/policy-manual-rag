import json
import re
from pathlib import Path

import tiktoken


CLEANED_PATH = Path("data/cleaned_pages.json")
OUTPUT_PATH = Path("data/sections.json")
ENCODING_NAME = "cl100k_base"
TOC_ENTRY_PATTERN = re.compile(r"(?P<title>.+?)\s*\.{2,}\s*(?P<page>\d+)")
SEARCH_WINDOW_PAGES = 1
MIN_SECTION_TOKENS = 30
MIN_TOC_MATCHES_PER_PAGE = 5


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_toc_entries(cleaned_pages: list[dict]) -> tuple[list[dict], set[int]]:
    toc_entries = []
    toc_pages = set()
    in_toc = False

    for page in cleaned_pages:
        page_text = normalize_whitespace(page["text"])

        if "Table of Contents" in page_text:
            in_toc = True
            page_text = page_text.replace("Table of Contents", "", 1).strip()

        if not in_toc:
            continue

        matches = list(TOC_ENTRY_PATTERN.finditer(page_text))
        for match in matches:
            toc_entries.append(
                {
                    "title": normalize_whitespace(match.group("title")),
                    "start_page": int(match.group("page")),
                }
            )

        if len(matches) >= MIN_TOC_MATCHES_PER_PAGE:
            toc_pages.add(page["page_number"])
            continue

        if toc_pages:
            break

    return toc_entries, toc_pages


def find_heading_anchor(entry: dict, pages_by_number: dict[int, str]) -> dict | None:
    title = entry["title"]
    search_start = entry["start_page"]
    search_end = search_start + SEARCH_WINDOW_PAGES

    for page_number in range(search_start, search_end + 1):
        page_text = pages_by_number.get(page_number)
        if not page_text:
            continue

        offset = page_text.find(title)
        if offset == -1:
            offset = page_text.lower().find(title.lower())

        if offset != -1:
            return {
                "title": title,
                "page_number": page_number,
                "offset": offset,
            }

    return None


def extract_section_text(
    start_anchor: dict, end_anchor: dict | None, pages_by_number: dict[int, str]
) -> tuple[str, list[int]]:
    start_page = start_anchor["page_number"]
    start_offset = start_anchor["offset"]

    if end_anchor is None:
        end_page = max(pages_by_number)
        end_offset = len(pages_by_number[end_page])
    else:
        end_page = end_anchor["page_number"]
        end_offset = end_anchor["offset"]

    page_numbers = sorted(
        page_number
        for page_number in pages_by_number
        if start_page <= page_number <= end_page
    )
    text_parts = []

    for index, page_number in enumerate(page_numbers):
        page_text = pages_by_number[page_number]

        if index == 0 and page_number == end_page:
            text_parts.append(page_text[start_offset:end_offset])
        elif index == 0:
            text_parts.append(page_text[start_offset:])
        elif page_number == end_page:
            text_parts.append(page_text[:end_offset])
        else:
            text_parts.append(page_text)

    return normalize_whitespace(" ".join(text_parts)), page_numbers


def has_meaningful_body(section_text: str, title: str) -> bool:
    if not section_text.startswith(title):
        return bool(section_text)

    body_text = section_text[len(title) :].strip(" :-")
    body_text = normalize_whitespace(body_text)
    return bool(re.search(r"[A-Za-z0-9]{5,}", body_text))


def build_sections(cleaned_pages: list[dict], toc_entries: list[dict]) -> tuple[list[dict], list[dict]]:
    pages_by_number = {page["page_number"]: page["text"] for page in cleaned_pages}
    anchors = []
    missing_entries = []

    for entry in toc_entries:
        anchor = find_heading_anchor(entry, pages_by_number)
        if anchor is None:
            missing_entries.append(entry)
            continue
        anchors.append(anchor)

    anchors.sort(key=lambda item: (item["page_number"], item["offset"]))
    sections = []

    for index, anchor in enumerate(anchors):
        next_anchor = anchors[index + 1] if index + 1 < len(anchors) else None
        section_text, page_numbers = extract_section_text(anchor, next_anchor, pages_by_number)

        if not has_meaningful_body(section_text, anchor["title"]):
            continue

        sections.append(
            {
                "titles": [anchor["title"]],
                "start_page": page_numbers[0],
                "end_page": page_numbers[-1],
                "page_numbers": page_numbers,
                "text": section_text,
            }
        )

    return sections, missing_entries


def merge_short_sections(sections: list[dict], encoding: tiktoken.Encoding) -> list[dict]:
    if not sections:
        return []

    merged_sections = []
    index = 0

    while index < len(sections):
        current = sections[index]
        current_tokens = len(encoding.encode(current["text"]))

        if current_tokens >= MIN_SECTION_TOKENS or len(sections) == 1:
            merged_sections.append(current)
            index += 1
            continue

        if index + 1 < len(sections):
            next_section = sections[index + 1]
            merged_sections.append(
                {
                    "titles": current["titles"] + next_section["titles"],
                    "start_page": current["start_page"],
                    "end_page": next_section["end_page"],
                    "page_numbers": sorted(
                        set(current["page_numbers"] + next_section["page_numbers"])
                    ),
                    "text": normalize_whitespace(f"{current['text']} {next_section['text']}"),
                }
            )
            index += 2
            continue

        previous = merged_sections.pop()
        merged_sections.append(
            {
                "titles": previous["titles"] + current["titles"],
                "start_page": previous["start_page"],
                "end_page": current["end_page"],
                "page_numbers": sorted(
                    set(previous["page_numbers"] + current["page_numbers"])
                ),
                "text": normalize_whitespace(f"{previous['text']} {current['text']}"),
            }
        )
        index += 1

    return merged_sections


def finalize_sections(sections: list[dict], encoding: tiktoken.Encoding) -> list[dict]:
    finalized_sections = []

    for index, section in enumerate(sections, start=1):
        token_count = len(encoding.encode(section["text"]))
        finalized_sections.append(
            {
                "section_id": f"section-{index}",
                "title": " | ".join(section["titles"]),
                "titles": section["titles"],
                "start_page": section["start_page"],
                "end_page": section["end_page"],
                "page_numbers": section["page_numbers"],
                "token_count": token_count,
                "text": section["text"],
            }
        )

    return finalized_sections


def run_split() -> dict:
    with CLEANED_PATH.open("r", encoding="utf-8") as f:
        cleaned_pages = json.load(f)

    toc_entries, toc_pages = parse_toc_entries(cleaned_pages)
    body_pages = [page for page in cleaned_pages if page["page_number"] not in toc_pages]
    encoding = tiktoken.get_encoding(ENCODING_NAME)

    sections, missing_entries = build_sections(body_pages, toc_entries)
    sections = merge_short_sections(sections, encoding)
    finalized_sections = finalize_sections(sections, encoding)

    output = {
        "metadata": {
            "toc_entry_count": len(toc_entries),
            "toc_pages": sorted(toc_pages),
            "missing_entries": missing_entries,
            "missing_entry_count": len(missing_entries),
            "min_section_tokens": MIN_SECTION_TOKENS,
        },
        "sections": finalized_sections,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    return output


if __name__ == "__main__":
    run_split()
