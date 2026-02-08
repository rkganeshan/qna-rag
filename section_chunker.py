from bs4 import BeautifulSoup
from typing import List, Dict
import re


def section_aware_chunking(
    html: str,
    source_url: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Dict]:
    """
    Step 3.5 of RAG:
    Chunk text by headings + paragraphs.

    Why this works better:
    - Preserves procedural sections
    - Keeps steps together
    - Improves retrieval precision
    """

    soup = BeautifulSoup(html, "html.parser")

    # Remove junk tags
    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()

    chunks = []

    # Find all headings
    headings = soup.find_all(["h1", "h2", "h3"])

    for heading in headings:
        section_title = heading.get_text(strip=True)

        # Collect all sibling text until the next heading
        section_text_parts = []
        sibling = heading.find_next_sibling()

        while sibling and sibling.name not in ["h1", "h2", "h3"]:
            text = sibling.get_text(" ", strip=True)
            if text:
                section_text_parts.append(text)
            sibling = sibling.find_next_sibling()

        if not section_text_parts:
            continue

        section_text = " ".join(section_text_parts)
        section_text = re.sub(r"\s+", " ", section_text).strip()

        # Chunk within the section if needed
        start = 0
        index = 0

        while start < len(section_text):
            end = start + chunk_size
            chunk_text = section_text[start:end]

            chunks.append({
                "text": chunk_text,
                "source": source_url,
                "section": section_title,
                "chunk_index": index,
            })

            index += 1
            start = end - chunk_overlap

    return chunks
